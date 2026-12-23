"""API routes for sentiment analysis."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.crud import (
    create_sentiment_record,
    delete_sentiment_record,
    get_sentiment_count,
    get_sentiment_history,
    get_sentiment_record_by_id,
    get_sentiment_stats,
)
from app.database import get_db
from app.logging_config import application_logger
from app.schemas import (
    HistoryResponse,
    SentimentRequest,
    SentimentResponse,
    StatsResponse,
)
from app.services import analyze_sentiment

router = APIRouter()


def _database_http_exception(
    error: SQLAlchemyError,
    detail: str,
    operation: str,
) -> HTTPException:
    """Convert a SQLAlchemy error to a safe public HTTP error."""
    if isinstance(error, OperationalError):
        status_code = 503
    else:
        status_code = 500

    application_logger.error(
        "database_failure operation=%s exception=%s http_status=%d",
        operation,
        type(error).__name__,
        status_code,
    )

    if status_code == 503:
        return HTTPException(
            status_code=503,
            detail="Database service is unavailable.",
        )
    return HTTPException(status_code=500, detail=detail)


@router.post(
    "/analyze",
    response_model=SentimentResponse,
    status_code=201,
    description="Analyze English text and return its sentiment scores.",
)
def analyze(
    request: SentimentRequest,
    db: Annotated[Session, Depends(get_db)],
) -> SentimentResponse:
    """Analyze and save the submitted text."""
    analysis = analyze_sentiment(request.text)

    try:
        record = create_sentiment_record(db, request.text, analysis)
        response = SentimentResponse.model_validate(record)
        db.commit()
    except SQLAlchemyError as error:
        raise _database_http_exception(
            error,
            "Unable to save sentiment analysis.",
            "create_sentiment_record",
        ) from error

    application_logger.info(
        "sentiment_record_created record_id=%d",
        record.id,
    )
    return response


@router.get(
    "/history",
    response_model=HistoryResponse,
    status_code=200,
    description="Retrieve paginated sentiment analysis history.",
)
def history(
    db: Annotated[Session, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=100)] = 10,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> HistoryResponse:
    """Retrieve a count and one ordered page of sentiment records."""
    try:
        total = get_sentiment_count(db)
        records = get_sentiment_history(db, limit, offset)
    except SQLAlchemyError as error:
        raise _database_http_exception(
            error,
            "Unable to retrieve sentiment history.",
            "get_sentiment_history",
        ) from error

    return HistoryResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=records,
    )


@router.get(
    "/history/{record_id}",
    response_model=SentimentResponse,
    status_code=200,
    description="Retrieve one sentiment record by its ID.",
)
def history_by_id(
    record_id: Annotated[int, Path(gt=0, le=2_147_483_647)],
    db: Annotated[Session, Depends(get_db)],
) -> SentimentResponse:
    """Retrieve one sentiment record or return a not-found response."""
    try:
        record = get_sentiment_record_by_id(db, record_id)
    except SQLAlchemyError as error:
        raise _database_http_exception(
            error,
            "Unable to retrieve sentiment record.",
            "get_sentiment_record_by_id",
        ) from error

    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Sentiment record not found.",
        )

    return SentimentResponse.model_validate(record)


@router.delete(
    "/history/{record_id}",
    status_code=204,
    description="Delete one sentiment record by its ID.",
)
def delete_history_by_id(
    record_id: Annotated[int, Path(gt=0, le=2_147_483_647)],
    db: Annotated[Session, Depends(get_db)],
) -> Response:
    """Delete one sentiment record and return an empty response."""
    try:
        deleted = delete_sentiment_record(db, record_id)
        if not deleted:
            raise HTTPException(
                status_code=404,
                detail="Sentiment record not found.",
            )
        db.commit()
    except SQLAlchemyError as error:
        raise _database_http_exception(
            error,
            "Unable to delete sentiment record.",
            "delete_sentiment_record",
        ) from error

    application_logger.info(
        "sentiment_record_deleted record_id=%d",
        record_id,
    )
    return Response(status_code=204)


@router.get(
    "/stats",
    response_model=StatsResponse,
    status_code=200,
    description="Retrieve aggregate sentiment statistics.",
)
def stats(db: Annotated[Session, Depends(get_db)]) -> StatsResponse:
    """Retrieve sentiment statistics from PostgreSQL."""
    try:
        statistics = get_sentiment_stats(db)
    except SQLAlchemyError as error:
        raise _database_http_exception(
            error,
            "Unable to retrieve sentiment statistics.",
            "get_sentiment_stats",
        ) from error

    return StatsResponse.model_validate(statistics)
