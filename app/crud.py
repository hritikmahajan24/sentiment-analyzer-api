"""Database operations for sentiment analysis records."""

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.models import SentimentRecord


def create_sentiment_record(
    db: Session,
    text: str,
    analysis: dict[str, str | float],
) -> SentimentRecord:
    """Add a sentiment record and flush generated database values."""
    record = SentimentRecord(text=text, **analysis)
    db.add(record)
    db.flush()
    return record


def get_sentiment_history(
    db: Session,
    limit: int,
    offset: int,
) -> list[SentimentRecord]:
    """Retrieve one page of sentiment records in newest-first order."""
    statement = (
        select(SentimentRecord)
        .order_by(
            SentimentRecord.created_at.desc(),
            SentimentRecord.id.desc(),
        )
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(statement).all())


def get_sentiment_count(db: Session) -> int:
    """Count all sentiment records without applying pagination."""
    statement = select(func.count()).select_from(SentimentRecord)
    return db.scalar(statement) or 0


def get_sentiment_record_by_id(
    db: Session,
    record_id: int,
) -> SentimentRecord | None:
    """Retrieve one sentiment record by primary key."""
    return db.get(SentimentRecord, record_id)


def delete_sentiment_record(db: Session, record_id: int) -> bool:
    """Delete one record atomically and report whether it existed."""
    statement = (
        delete(SentimentRecord)
        .where(SentimentRecord.id == record_id)
        .returning(SentimentRecord.id)
    )
    deleted_id = db.execute(statement).scalar_one_or_none()
    return deleted_id is not None


def get_sentiment_stats(db: Session) -> dict[str, int | float | None]:
    """Calculate all sentiment statistics with one database query."""
    statement = (
        select(
            func.count().label("total_reviews"),
            func.count()
            .filter(SentimentRecord.sentiment == "positive")
            .label("positive_count"),
            func.count()
            .filter(SentimentRecord.sentiment == "negative")
            .label("negative_count"),
            func.count()
            .filter(SentimentRecord.sentiment == "neutral")
            .label("neutral_count"),
            func.avg(SentimentRecord.compound_score).label(
                "average_compound_score"
            ),
        )
        .select_from(SentimentRecord)
    )
    result = db.execute(statement).one()
    return {
        "total_reviews": result.total_reviews,
        "positive_count": result.positive_count,
        "negative_count": result.negative_count,
        "neutral_count": result.neutral_count,
        "average_compound_score": result.average_compound_score,
    }
