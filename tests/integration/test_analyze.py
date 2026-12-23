"""API integration tests for sentiment analysis requests."""

from datetime import datetime
from math import isfinite
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.engine import Connection, Row

from app.models import SentimentRecord

pytestmark = [
    pytest.mark.integration,
    pytest.mark.api,
    pytest.mark.database,
]

RESPONSE_FIELDS = {
    "id",
    "text",
    "sentiment",
    "compound_score",
    "positive_score",
    "negative_score",
    "neutral_score",
    "created_at",
}
VALID_SENTIMENTS = {"positive", "negative", "neutral"}


def _record_count(db_connection: Connection) -> int:
    """Return the current number of sentiment records."""
    statement = select(func.count()).select_from(SentimentRecord)
    return db_connection.execute(statement).scalar_one()


def _fetch_record(
    db_connection: Connection,
    record_id: int,
) -> Row[Any]:
    """Retrieve one test record using SQLAlchemy Core."""
    statement = select(
        SentimentRecord.text,
        SentimentRecord.sentiment,
        SentimentRecord.compound_score,
        SentimentRecord.positive_score,
        SentimentRecord.negative_score,
        SentimentRecord.neutral_score,
        SentimentRecord.created_at,
    ).where(
        SentimentRecord.id == record_id,
    )
    return db_connection.execute(statement).one()


def _parse_created_at(value: str) -> datetime:
    """Parse an ISO timestamp and require timezone information."""
    created_at = datetime.fromisoformat(value)
    assert created_at.tzinfo is not None
    assert created_at.utcoffset() is not None
    return created_at


def _assert_response_contract(
    response_data: dict[str, Any],
    submitted_text: str,
) -> datetime:
    """Verify the complete POST /analyze response contract."""
    assert set(response_data) == RESPONSE_FIELDS

    record_id = response_data["id"]
    assert type(record_id) is int
    assert record_id > 0

    assert response_data["text"] == submitted_text
    assert response_data["sentiment"] in VALID_SENTIMENTS

    compound_score = response_data["compound_score"]
    positive_score = response_data["positive_score"]
    negative_score = response_data["negative_score"]
    neutral_score = response_data["neutral_score"]

    assert type(compound_score) is float
    assert type(positive_score) is float
    assert type(negative_score) is float
    assert type(neutral_score) is float

    assert -1.0 <= compound_score <= 1.0
    assert 0.0 <= positive_score <= 1.0
    assert 0.0 <= negative_score <= 1.0
    assert 0.0 <= neutral_score <= 1.0

    assert isfinite(compound_score)
    assert isfinite(positive_score)
    assert isfinite(negative_score)
    assert isfinite(neutral_score)

    created_at = response_data["created_at"]
    assert isinstance(created_at, str)
    return _parse_created_at(created_at)


def _assert_persisted_record(
    db_connection: Connection,
    response_data: dict[str, Any],
    submitted_text: str,
) -> None:
    """Compare the response with the stored database record."""
    record_id = response_data["id"]
    record = _fetch_record(db_connection, record_id)

    assert record.text == submitted_text
    assert record.sentiment == response_data["sentiment"]
    assert record.compound_score == pytest.approx(
        response_data["compound_score"],
        abs=1e-6,
    )
    assert record.positive_score == pytest.approx(
        response_data["positive_score"],
        abs=1e-6,
    )
    assert record.negative_score == pytest.approx(
        response_data["negative_score"],
        abs=1e-6,
    )
    assert record.neutral_score == pytest.approx(
        response_data["neutral_score"],
        abs=1e-6,
    )

    response_created_at = _parse_created_at(
        response_data["created_at"]
    )
    assert (
        abs(
            response_created_at.timestamp()
            - record.created_at.timestamp()
        )
        < 1e-6
    )


def _assert_validation_error(
    response,
    error_type: str,
    field_name: str | None = None,
) -> None:
    """Verify a FastAPI validation response structure."""
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert isinstance(detail, list)
    assert detail
    assert detail[0]["type"] == error_type
    assert detail[0]["loc"][0] == "body"
    if field_name is not None:
        assert detail[0]["loc"][1] == field_name


@pytest.mark.parametrize(
    ("text", "expected_sentiment"),
    [
        pytest.param(
            "I absolutely love this product!",
            "positive",
            id="positive",
        ),
        pytest.param(
            "I hate this awful product!",
            "negative",
            id="negative",
        ),
        pytest.param(
            "The package contains three items.",
            "neutral",
            id="neutral",
        ),
    ],
)
def test_post_analyze_persists_classified_sentiment(
    client,
    db_connection: Connection,
    text: str,
    expected_sentiment: str,
) -> None:
    """Verify successful classification, response, and database persistence."""
    count_before = _record_count(db_connection)

    response = client.post("/analyze", json={"text": text})

    assert response.status_code == 201
    response_data = response.json()
    _assert_response_contract(response_data, text)
    assert response_data["sentiment"] == expected_sentiment

    compound_score = response_data["compound_score"]
    if expected_sentiment == "positive":
        assert compound_score >= 0.05
    elif expected_sentiment == "negative":
        assert compound_score <= -0.05
    else:
        assert -0.05 < compound_score < 0.05

    assert _record_count(db_connection) == count_before + 1
    _assert_persisted_record(db_connection, response_data, text)
    assert db_connection.in_transaction()


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("A", id="single-visible-character"),
        pytest.param("x" * 5000, id="exactly-5000-characters"),
        pytest.param("Line one\nLine two", id="multiline"),
        pytest.param("こんにちは", id="unicode"),
        pytest.param(
            f"I love this product! {chr(128522)}",
            id="emoji",
        ),
        pytest.param(
            "  I love this product!  ",
            id="leading-and-trailing-whitespace",
        ),
        pytest.param("I love this product?!", id="punctuation"),
        pytest.param(
            'The product is "excellent" and \'wonderful\'.',
            id="apostrophe-and-quotation-marks",
        ),
    ],
)
def test_post_analyze_accepts_additional_valid_text(
    client,
    db_connection: Connection,
    text: str,
) -> None:
    """Verify additional valid input is preserved and persisted."""
    count_before = _record_count(db_connection)

    response = client.post("/analyze", json={"text": text})

    assert response.status_code == 201
    response_data = response.json()
    _assert_response_contract(response_data, text)
    assert _record_count(db_connection) == count_before + 1
    _assert_persisted_record(db_connection, response_data, text)
    assert db_connection.in_transaction()


@pytest.mark.parametrize(
    ("payload", "error_type", "field_name"),
    [
        pytest.param(
            {"text": ""},
            "string_too_short",
            "text",
            id="empty-string",
        ),
        pytest.param(
            {"text": "   "},
            "value_error",
            "text",
            id="spaces-only",
        ),
        pytest.param(
            {"text": "\t"},
            "value_error",
            "text",
            id="tabs-only",
        ),
        pytest.param(
            {"text": "\n"},
            "value_error",
            "text",
            id="newlines-only",
        ),
        pytest.param(
            {"text": " \t\n "},
            "value_error",
            "text",
            id="mixed-whitespace",
        ),
        pytest.param(
            {"text": "x" * 5001},
            "string_too_long",
            "text",
            id="5001-characters",
        ),
        pytest.param({}, "missing", "text", id="missing-text"),
        pytest.param(
            {"text": None},
            "string_type",
            "text",
            id="null-text",
        ),
        pytest.param(
            {"text": 123},
            "string_type",
            "text",
            id="integer-text",
        ),
        pytest.param(
            {"text": 1.5},
            "string_type",
            "text",
            id="float-text",
        ),
        pytest.param(
            {"text": True},
            "string_type",
            "text",
            id="boolean-text",
        ),
        pytest.param(
            {"text": []},
            "string_type",
            "text",
            id="list-text",
        ),
        pytest.param(
            {"text": {}},
            "string_type",
            "text",
            id="dictionary-text",
        ),
        pytest.param(
            {"review": "I love this product!"},
            "missing",
            "text",
            id="incorrect-field-name",
        ),
    ],
)
def test_post_analyze_rejects_invalid_payload_without_persisting(
    client,
    db_connection: Connection,
    payload: dict[str, Any],
    error_type: str,
    field_name: str,
) -> None:
    """Verify invalid field values return 422 and create no record."""
    count_before = _record_count(db_connection)

    response = client.post("/analyze", json=payload)

    _assert_validation_error(response, error_type, field_name)
    assert _record_count(db_connection) == count_before
    assert db_connection.in_transaction()


@pytest.mark.parametrize(
    ("request_kwargs", "error_type"),
    [
        pytest.param({}, "missing", id="missing-request-body"),
        pytest.param(
            {
                "content": b'{"text":',
                "headers": {"content-type": "application/json"},
            },
            "json_invalid",
            id="malformed-json",
        ),
        pytest.param(
            {"json": ["I love this product!"]},
            "model_attributes_type",
            id="invalid-top-level-array",
        ),
    ],
)
def test_post_analyze_rejects_invalid_request_body_without_persisting(
    client,
    db_connection: Connection,
    request_kwargs: dict[str, Any],
    error_type: str,
) -> None:
    """Verify invalid request bodies return 422 and create no record."""
    count_before = _record_count(db_connection)

    response = client.post("/analyze", **request_kwargs)

    _assert_validation_error(response, error_type)
    assert _record_count(db_connection) == count_before
    assert db_connection.in_transaction()


def test_multiple_post_analyze_requests_create_distinct_records(
    client,
    db_connection: Connection,
) -> None:
    """Verify sequential requests persist separate records."""
    texts = [
        "I love this product!",
        "I hate this awful product!",
        "The package contains three items.",
    ]
    count_before = _record_count(db_connection)
    responses = []

    for text in texts:
        response = client.post("/analyze", json={"text": text})
        assert response.status_code == 201
        response_data = response.json()
        _assert_response_contract(response_data, text)
        responses.append(response_data)

    record_ids = [response["id"] for response in responses]
    assert len(record_ids) == len(set(record_ids))
    assert _record_count(db_connection) == count_before + len(texts)

    for response_data, text in zip(responses, texts, strict=True):
        _assert_persisted_record(db_connection, response_data, text)

    assert db_connection.in_transaction()
