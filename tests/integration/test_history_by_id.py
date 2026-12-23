"""API integration tests for individual sentiment record retrieval."""

from datetime import datetime
from math import isfinite
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.engine import Connection
from sqlalchemy.orm import Session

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
MAX_POSTGRES_INTEGER = 2_147_483_647


def _record_count(db_connection: Connection) -> int:
    """Return the current number of sentiment records."""
    statement = select(func.count()).select_from(SentimentRecord)
    return db_connection.execute(statement).scalar_one()


def _get_missing_id(db_connection: Connection) -> int:
    """Derive an absent positive ID from the current test data."""
    maximum_id = db_connection.execute(
        select(func.max(SentimentRecord.id))
    ).scalar_one()
    if maximum_id is None:
        return 1
    return maximum_id + 1


def _fetch_record(
    db_connection: Connection,
    record_id: int,
) -> Any:
    """Retrieve one record by ID using SQLAlchemy Core."""
    statement = select(
        SentimentRecord.id,
        SentimentRecord.text,
        SentimentRecord.sentiment,
        SentimentRecord.compound_score,
        SentimentRecord.positive_score,
        SentimentRecord.negative_score,
        SentimentRecord.neutral_score,
        SentimentRecord.created_at,
    ).where(SentimentRecord.id == record_id)
    return db_connection.execute(statement).one()


def _parse_created_at(value: str) -> datetime:
    """Parse an ISO timestamp and require timezone information."""
    created_at = datetime.fromisoformat(value)
    assert created_at.tzinfo is not None
    assert created_at.utcoffset() is not None
    return created_at


def _assert_response_contract(
    response_data: dict[str, Any],
    expected_text: str,
) -> datetime:
    """Verify the complete successful response contract."""
    assert set(response_data) == RESPONSE_FIELDS
    assert type(response_data["id"]) is int
    assert response_data["id"] > 0
    assert response_data["text"] == expected_text
    assert response_data["sentiment"] in VALID_SENTIMENTS

    for field_name in (
        "compound_score",
        "positive_score",
        "negative_score",
        "neutral_score",
    ):
        assert type(response_data[field_name]) is float
        assert isfinite(response_data[field_name])

    assert -1.0 <= response_data["compound_score"] <= 1.0
    assert 0.0 <= response_data["positive_score"] <= 1.0
    assert 0.0 <= response_data["negative_score"] <= 1.0
    assert 0.0 <= response_data["neutral_score"] <= 1.0

    assert isinstance(response_data["created_at"], str)
    return _parse_created_at(response_data["created_at"])


def _assert_response_matches_record(
    response_data: dict[str, Any],
    record: Any,
) -> None:
    """Compare an API response with an independently stored row."""
    assert response_data["id"] == record.id
    assert response_data["text"] == record.text
    assert response_data["sentiment"] == record.sentiment
    assert response_data["compound_score"] == pytest.approx(
        record.compound_score,
        abs=1e-6,
    )
    assert response_data["positive_score"] == pytest.approx(
        record.positive_score,
        abs=1e-6,
    )
    assert response_data["negative_score"] == pytest.approx(
        record.negative_score,
        abs=1e-6,
    )
    assert response_data["neutral_score"] == pytest.approx(
        record.neutral_score,
        abs=1e-6,
    )
    assert _parse_created_at(
        response_data["created_at"]
    ) == record.created_at


def _snapshot_records(db_connection: Connection) -> list[dict[str, Any]]:
    """Return a stable column-level database snapshot."""
    statement = (
        select(
            SentimentRecord.id,
            SentimentRecord.text,
            SentimentRecord.sentiment,
            SentimentRecord.compound_score,
            SentimentRecord.positive_score,
            SentimentRecord.negative_score,
            SentimentRecord.neutral_score,
            SentimentRecord.created_at,
        )
        .order_by(SentimentRecord.id)
    )
    return list(db_connection.execute(statement).mappings().all())


def _create_record(
    client,
    text: str,
) -> dict[str, Any]:
    """Create one record through POST /analyze."""
    response = client.post("/analyze", json={"text": text})
    assert response.status_code == 201
    return response.json()


def _assert_404(response) -> None:
    """Verify the exact public missing-record response."""
    assert response.status_code == 404
    assert response.json() == {
        "detail": "Sentiment record not found."
    }


def _assert_422_path_error(
    response,
    error_type: str,
) -> None:
    """Verify path validation structure and intended error type."""
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert isinstance(detail, list)
    assert detail
    assert detail[0]["type"] == error_type
    assert detail[0]["loc"] == ["path", "record_id"]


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
def test_get_history_by_id_returns_created_sentiment(
    client,
    db_connection: Connection,
    text: str,
    expected_sentiment: str,
) -> None:
    """Verify successful primary-key retrieval for each sentiment."""
    created = _create_record(client, text)
    record_id = created["id"]

    response = client.get(f"/history/{record_id}")

    assert response.status_code == 200
    response_data = response.json()
    _assert_response_contract(response_data, text)
    assert response_data["sentiment"] == expected_sentiment
    assert response_data["id"] == created["id"]
    assert response_data["text"] == created["text"]
    assert response_data["sentiment"] == created["sentiment"]
    assert response_data["compound_score"] == pytest.approx(
        created["compound_score"],
        abs=1e-6,
    )
    assert _parse_created_at(
        response_data["created_at"]
    ) == _parse_created_at(created["created_at"])

    stored = _fetch_record(db_connection, record_id)
    _assert_response_matches_record(response_data, stored)
    assert db_connection.in_transaction()


def test_multiple_record_retrieval_returns_the_intended_record(
    client,
) -> None:
    """Verify first, middle, and last generated IDs are not substituted."""
    created = [
        _create_record(client, "I love this product!"),
        _create_record(client, "I hate this awful product!"),
        _create_record(client, "The package contains three items."),
    ]

    for created_record in (created[0], created[1], created[2]):
        response = client.get(f"/history/{created_record['id']}")
        assert response.status_code == 200
        response_data = response.json()
        assert response_data["id"] == created_record["id"]
        assert response_data["text"] == created_record["text"]
        assert response_data["sentiment"] == created_record["sentiment"]


def test_repeated_record_retrieval_is_identical_and_read_only(
    client,
    db_connection: Connection,
) -> None:
    """Verify repeated GET requests return identical data."""
    created = _create_record(client, "I love this product!")
    record_id = created["id"]
    before_count = _record_count(db_connection)
    before_snapshot = _snapshot_records(db_connection)

    responses = [
        client.get(f"/history/{record_id}")
        for _ in range(3)
    ]

    assert all(response.status_code == 200 for response in responses)
    response_data = [response.json() for response in responses]
    assert response_data[0] == response_data[1] == response_data[2]
    assert _record_count(db_connection) == before_count
    assert _snapshot_records(db_connection) == before_snapshot
    assert db_connection.in_transaction()


def test_missing_record_in_empty_database_returns_404(
    client,
    db_connection: Connection,
) -> None:
    """Verify a derived absent ID returns the exact public 404 response."""
    assert _record_count(db_connection) == 0
    missing_id = _get_missing_id(db_connection)
    assert _record_count(db_connection) == 0

    response = client.get(f"/history/{missing_id}")

    _assert_404(response)
    assert _record_count(db_connection) == 0
    assert db_connection.in_transaction()


def test_missing_record_with_other_records_returns_404(
    client,
    db_connection: Connection,
) -> None:
    """Verify an absent ID does not return an unrelated record."""
    created = _create_record(client, "I love this product!")
    before_snapshot = _snapshot_records(db_connection)
    missing_id = _get_missing_id(db_connection)
    assert missing_id != created["id"]

    response = client.get(f"/history/{missing_id}")

    _assert_404(response)
    assert _snapshot_records(db_connection) == before_snapshot
    assert db_connection.in_transaction()


@pytest.mark.parametrize(
    ("record_id", "error_type"),
    [
        pytest.param("0", "greater_than", id="zero"),
        pytest.param("-1", "greater_than", id="negative-one"),
        pytest.param("-100", "greater_than", id="negative-hundred"),
        pytest.param("abc", "int_parsing", id="letters"),
        pytest.param("invalid", "int_parsing", id="invalid-word"),
        pytest.param("1.5", "int_parsing", id="decimal"),
        pytest.param("12abc", "int_parsing", id="mixed"),
        pytest.param("true", "int_parsing", id="true"),
        pytest.param("null", "int_parsing", id="null"),
    ],
)
def test_invalid_path_parameters_return_422_without_changes(
    client,
    db_connection: Connection,
    record_id: str,
    error_type: str,
) -> None:
    """Verify invalid path IDs are rejected before database work."""
    before_count = _record_count(db_connection)
    before_snapshot = _snapshot_records(db_connection)

    response = client.get(f"/history/{record_id}")

    _assert_422_path_error(response, error_type)
    assert _record_count(db_connection) == before_count
    assert _snapshot_records(db_connection) == before_snapshot
    assert db_connection.in_transaction()


def test_maximum_integer_id_is_absent_and_returns_404(
    client,
    db_connection: Connection,
) -> None:
    """Verify the maximum PostgreSQL integer ID is safely absent."""
    count = db_connection.execute(
        select(func.count())
        .select_from(SentimentRecord)
        .where(SentimentRecord.id == MAX_POSTGRES_INTEGER)
    ).scalar_one()
    assert count == 0

    response = client.get(
        f"/history/{MAX_POSTGRES_INTEGER}"
    )

    _assert_404(response)


def test_id_above_postgres_integer_range_is_rejected(
    client,
) -> None:
    """Verify IDs above PostgreSQL INTEGER range are rejected as 422."""
    response = client.get(
        f"/history/{MAX_POSTGRES_INTEGER + 1}"
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("こんにちは", id="unicode"),
        pytest.param(
            f"I love this product! {chr(128522)}",
            id="emoji",
        ),
        pytest.param(
            "I don't like this product.",
            id="apostrophe",
        ),
        pytest.param(
            'The product is "excellent".',
            id="double-quotation-marks",
        ),
        pytest.param("Line one\nLine two", id="multiline"),
        pytest.param(
            "  I love this product!  ",
            id="leading-and-trailing-whitespace",
        ),
        pytest.param("x" * 5000, id="exactly-5000-characters"),
    ],
)
def test_special_text_is_preserved_by_record_retrieval(
    client,
    text: str,
) -> None:
    """Verify special text is returned exactly from storage."""
    created = _create_record(client, text)

    response = client.get(f"/history/{created['id']}")

    assert response.status_code == 200
    response_data = response.json()
    assert response_data["text"] == text
    assert response_data["id"] == created["id"]


def test_read_only_requests_leave_database_unchanged(
    client,
    db_connection: Connection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify successful, missing, and invalid GET requests are read-only."""
    created = _create_record(client, "I love this product!")
    missing_id = _get_missing_id(db_connection)
    before_count = _record_count(db_connection)
    before_snapshot = _snapshot_records(db_connection)

    commit_calls = []
    original_commit = Session.commit

    def commit_spy(
        session: Session,
        *args,
        **kwargs,
    ) -> None:
        commit_calls.append(session)
        original_commit(session, *args, **kwargs)

    monkeypatch.setattr(Session, "commit", commit_spy)

    success_response = client.get(f"/history/{created['id']}")
    missing_response = client.get(f"/history/{missing_id}")
    invalid_response = client.get("/history/0")

    assert success_response.status_code == 200
    _assert_404(missing_response)
    assert invalid_response.status_code == 422
    assert commit_calls == []
    assert _record_count(db_connection) == before_count
    assert _snapshot_records(db_connection) == before_snapshot
    assert db_connection.in_transaction()


def test_cross_endpoint_record_consistency(
    client,
    db_connection: Connection,
) -> None:
    """Verify POST, history list, and record lookup agree."""
    text = "I absolutely love this product!"
    created = _create_record(client, text)
    record_id = created["id"]

    history_response = client.get("/history")
    lookup_response = client.get(f"/history/{record_id}")

    assert history_response.status_code == 200
    assert lookup_response.status_code == 200
    history_item = next(
        item
        for item in history_response.json()["items"]
        if item["id"] == record_id
    )
    lookup_data = lookup_response.json()

    assert lookup_data == history_item
    assert lookup_data["text"] == created["text"]
    assert lookup_data["sentiment"] == created["sentiment"]
    assert lookup_data["compound_score"] == pytest.approx(
        created["compound_score"],
        abs=1e-6,
    )
    assert _fetch_record(db_connection, record_id).text == text
