"""API integration tests for paginated sentiment history."""

from datetime import UTC, datetime, timedelta
from math import isfinite
from typing import Any

import pytest
from sqlalchemy import func, insert, select
from sqlalchemy.engine import Connection
from sqlalchemy.orm import Session

from app.models import SentimentRecord

pytestmark = [
    pytest.mark.integration,
    pytest.mark.api,
    pytest.mark.database,
]

TOP_LEVEL_FIELDS = {"total", "limit", "offset", "items"}
ITEM_FIELDS = {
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


def _score_values(sentiment: str) -> dict[str, float]:
    """Return valid, deterministic score values for a sentiment label."""
    if sentiment == "positive":
        return {
            "compound_score": 0.6696,
            "positive_score": 0.6,
            "negative_score": 0.0,
            "neutral_score": 0.4,
        }
    if sentiment == "negative":
        return {
            "compound_score": -0.6696,
            "positive_score": 0.0,
            "negative_score": 0.6,
            "neutral_score": 0.4,
        }
    return {
        "compound_score": 0.0,
        "positive_score": 0.0,
        "negative_score": 0.0,
        "neutral_score": 1.0,
    }


def _record_spec(
    index: int,
    created_at: datetime,
) -> dict[str, object]:
    """Build one valid synthetic SentimentRecord value."""
    sentiments = ("positive", "negative", "neutral")
    sentiment = sentiments[index % len(sentiments)]
    return {
        "text": f"history review {index}",
        "sentiment": sentiment,
        "created_at": created_at,
        **_score_values(sentiment),
    }


def _insert_records(
    db_connection: Connection,
    specs: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Insert synthetic rows and return their generated IDs and values."""
    statement = (
        insert(SentimentRecord)
        .returning(SentimentRecord.id)
    )
    inserted_ids = db_connection.execute(statement, specs).scalars().all()

    records = []
    for record_id, spec in zip(inserted_ids, specs, strict=True):
        records.append({"id": record_id, **spec})
    return records


def _insert_controlled_records(
    db_connection: Connection,
    count: int,
) -> list[dict[str, object]]:
    """Insert records with decreasing fixed timestamps."""
    base_time = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    specs = [
        _record_spec(
            index,
            base_time - timedelta(minutes=index),
        )
        for index in range(count)
    ]
    return _insert_records(db_connection, specs)


def _parse_created_at(value: str) -> datetime:
    """Parse an ISO timestamp and require timezone information."""
    created_at = datetime.fromisoformat(value)
    assert created_at.tzinfo is not None
    assert created_at.utcoffset() is not None
    return created_at


def _assert_item_contract(item: dict[str, Any]) -> datetime:
    """Verify the response contract for one history item."""
    assert set(item) == ITEM_FIELDS
    assert type(item["id"]) is int
    assert item["id"] > 0
    assert isinstance(item["text"], str)
    assert item["sentiment"] in VALID_SENTIMENTS

    for field_name in (
        "compound_score",
        "positive_score",
        "negative_score",
        "neutral_score",
    ):
        assert type(item[field_name]) is float
        assert isfinite(item[field_name])

    assert -1.0 <= item["compound_score"] <= 1.0
    assert 0.0 <= item["positive_score"] <= 1.0
    assert 0.0 <= item["negative_score"] <= 1.0
    assert 0.0 <= item["neutral_score"] <= 1.0

    assert isinstance(item["created_at"], str)
    return _parse_created_at(item["created_at"])


def _assert_history_response(
    response,
    *,
    total: int,
    limit: int,
    offset: int,
    expected_ids: list[int],
) -> list[dict[str, Any]]:
    """Verify top-level history metadata and item ordering."""
    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == TOP_LEVEL_FIELDS
    assert payload["total"] == total
    assert payload["limit"] == limit
    assert payload["offset"] == offset
    assert len(payload["items"]) == len(expected_ids)
    assert [item["id"] for item in payload["items"]] == expected_ids

    for item in payload["items"]:
        _assert_item_contract(item)
    return payload["items"]


def _snapshot_records(db_connection: Connection) -> list[dict[str, Any]]:
    """Return a stable, column-level snapshot of all test records."""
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


def _assert_query_error(
    response,
    expected_parameters: set[str],
) -> None:
    """Verify query validation locations without brittle messages."""
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert isinstance(detail, list)
    assert detail
    locations = {
        tuple(error["loc"])
        for error in detail
    }
    assert all(location[0] == "query" for location in locations)
    assert {location[1] for location in locations} == expected_parameters


def _assert_record_matches(
    item: dict[str, Any],
    record: dict[str, object],
) -> None:
    """Compare a history item with an independently created record."""
    assert item["id"] == record["id"]
    assert item["text"] == record["text"]
    assert item["sentiment"] == record["sentiment"]
    assert item["compound_score"] == pytest.approx(
        record["compound_score"],
        abs=1e-6,
    )
    assert item["positive_score"] == pytest.approx(
        record["positive_score"],
        abs=1e-6,
    )
    assert item["negative_score"] == pytest.approx(
        record["negative_score"],
        abs=1e-6,
    )
    assert item["neutral_score"] == pytest.approx(
        record["neutral_score"],
        abs=1e-6,
    )
    assert _parse_created_at(item["created_at"]) == record["created_at"]


@pytest.fixture
def controlled_history(
    db_connection: Connection,
) -> list[dict[str, object]]:
    """Create 25 fixed-timestamp records for pagination tests."""
    return _insert_controlled_records(db_connection, 25)


def test_empty_history_returns_exact_empty_response(
    client,
    db_connection: Connection,
) -> None:
    """Verify an empty test database returns an empty first page."""
    assert _record_count(db_connection) == 0

    response = client.get("/history")

    _assert_history_response(
        response,
        total=0,
        limit=10,
        offset=0,
        expected_ids=[],
    )
    assert response.json()["items"] == []
    assert db_connection.in_transaction()


def test_single_record_history_matches_created_record(
    client,
    db_connection: Connection,
) -> None:
    """Verify one POST-created record appears in history."""
    text = "I absolutely love this product!"
    create_response = client.post("/analyze", json={"text": text})
    assert create_response.status_code == 201
    created = create_response.json()

    response = client.get("/history")

    items = _assert_history_response(
        response,
        total=1,
        limit=10,
        offset=0,
        expected_ids=[created["id"]],
    )
    assert items[0]["text"] == text
    assert items[0]["sentiment"] == created["sentiment"]
    assert items[0]["compound_score"] == pytest.approx(
        created["compound_score"],
        abs=1e-6,
    )
    assert _parse_created_at(items[0]["created_at"]) == _parse_created_at(
        created["created_at"]
    )


def test_multiple_records_return_all_items_in_expected_order(
    client,
    db_connection: Connection,
) -> None:
    """Verify positive, negative, and neutral records are all returned."""
    base_time = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    specs = [
        _record_spec(0, base_time),
        _record_spec(1, base_time - timedelta(minutes=1)),
        _record_spec(2, base_time - timedelta(minutes=2)),
    ]
    records = _insert_records(db_connection, specs)

    response = client.get("/history")

    items = _assert_history_response(
        response,
        total=3,
        limit=10,
        offset=0,
        expected_ids=[record["id"] for record in records],
    )
    for item, record in zip(items, records, strict=True):
        _assert_record_matches(item, record)


def test_default_pagination_returns_first_ten_records(
    client,
    db_connection: Connection,
) -> None:
    """Verify default limit and offset on a dataset larger than ten."""
    records = _insert_controlled_records(db_connection, 12)
    expected_ids = [record["id"] for record in records[:10]]

    response = client.get("/history")

    _assert_history_response(
        response,
        total=12,
        limit=10,
        offset=0,
        expected_ids=expected_ids,
    )


@pytest.mark.parametrize(
    ("limit", "offset", "expected_count"),
    [
        pytest.param(1, 0, 1, id="limit-1-offset-0"),
        pytest.param(5, 0, 5, id="limit-5-offset-0"),
        pytest.param(5, 5, 5, id="limit-5-offset-5"),
        pytest.param(10, 0, 10, id="limit-10-offset-0"),
        pytest.param(10, 10, 10, id="limit-10-offset-10"),
        pytest.param(10, 20, 5, id="limit-10-offset-20"),
        pytest.param(10, 25, 0, id="limit-10-offset-25"),
        pytest.param(10, 100, 0, id="limit-10-offset-100"),
        pytest.param(100, 0, 25, id="limit-100-offset-0"),
    ],
)
def test_custom_pagination_returns_expected_page(
    client,
    controlled_history: list[dict[str, object]],
    limit: int,
    offset: int,
    expected_count: int,
) -> None:
    """Verify custom pagination metadata, count, and ordering."""
    expected_records = sorted(
        controlled_history,
        key=lambda record: (
            record["created_at"],
            record["id"],
        ),
        reverse=True,
    )
    expected_ids = [
        record["id"]
        for record in expected_records[offset : offset + limit]
    ]

    response = client.get(
        "/history",
        params={"limit": limit, "offset": offset},
    )

    _assert_history_response(
        response,
        total=25,
        limit=limit,
        offset=offset,
        expected_ids=expected_ids,
    )
    assert len(expected_ids) == expected_count


def test_maximum_limit_returns_exactly_100(
    client,
    db_connection: Connection,
) -> None:
    """Verify limit=100 is accepted and returns exactly 100 records."""
    records = _insert_controlled_records(db_connection, 101)
    expected_ids = [
        record["id"] for record in records[:100]
    ]

    response = client.get(
        "/history",
        params={"limit": 100, "offset": 0},
    )

    _assert_history_response(
        response,
        total=101,
        limit=100,
        offset=0,
        expected_ids=expected_ids,
    )


def test_timestamp_order_conflicts_with_id_order(
    client,
    db_connection: Connection,
) -> None:
    """Verify newer timestamps appear first despite lower IDs."""
    newer_time = datetime(2026, 1, 2, tzinfo=UTC)
    older_time = datetime(2026, 1, 1, tzinfo=UTC)
    records = _insert_records(
        db_connection,
        [
            _record_spec(0, newer_time),
            _record_spec(1, older_time),
        ],
    )

    response = client.get("/history")

    assert records[0]["id"] < records[1]["id"]
    _assert_history_response(
        response,
        total=2,
        limit=10,
        offset=0,
        expected_ids=[records[0]["id"], records[1]["id"]],
    )


def test_equal_timestamp_uses_descending_id(
    client,
    db_connection: Connection,
) -> None:
    """Verify higher IDs appear first for identical timestamps."""
    fixed_time = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    records = _insert_records(
        db_connection,
        [
            _record_spec(0, fixed_time),
            _record_spec(1, fixed_time),
            _record_spec(2, fixed_time),
        ],
    )

    response = client.get("/history")

    expected_ids = [
        record["id"] for record in reversed(records)
    ]
    _assert_history_response(
        response,
        total=3,
        limit=10,
        offset=0,
        expected_ids=expected_ids,
    )


def test_mixed_timestamp_groups_have_complete_expected_order(
    client,
    db_connection: Connection,
) -> None:
    """Verify timestamp groups and ID ties use the full ordering."""
    t1 = datetime(2026, 1, 1, tzinfo=UTC)
    t2 = datetime(2026, 1, 2, tzinfo=UTC)
    t3 = datetime(2026, 1, 3, tzinfo=UTC)
    records = _insert_records(
        db_connection,
        [
            _record_spec(0, t2),
            _record_spec(1, t1),
            _record_spec(2, t2),
            _record_spec(3, t3),
            _record_spec(4, t2),
        ],
    )
    expected = sorted(
        records,
        key=lambda record: (
            record["created_at"],
            record["id"],
        ),
        reverse=True,
    )

    response = client.get("/history")

    _assert_history_response(
        response,
        total=5,
        limit=10,
        offset=0,
        expected_ids=[record["id"] for record in expected],
    )


def test_equal_timestamp_group_crosses_page_boundary(
    client,
    db_connection: Connection,
) -> None:
    """Verify equal-timestamp ID ordering remains correct across pages."""
    fixed_time = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    records = _insert_records(
        db_connection,
        [
            _record_spec(index, fixed_time)
            for index in range(7)
        ],
    )
    expected_ids = [
        record["id"] for record in reversed(records)
    ]

    first_page = client.get(
        "/history",
        params={"limit": 3, "offset": 0},
    )
    second_page = client.get(
        "/history",
        params={"limit": 3, "offset": 3},
    )

    _assert_history_response(
        first_page,
        total=7,
        limit=3,
        offset=0,
        expected_ids=expected_ids[:3],
    )
    _assert_history_response(
        second_page,
        total=7,
        limit=3,
        offset=3,
        expected_ids=expected_ids[3:6],
    )


def test_consecutive_pages_are_complete_consistent_and_repeatable(
    client,
    controlled_history: list[dict[str, object]],
) -> None:
    """Verify consecutive pages contain every record exactly once."""
    expected_records = sorted(
        controlled_history,
        key=lambda record: (
            record["created_at"],
            record["id"],
        ),
        reverse=True,
    )
    expected_ids = [
        record["id"] for record in expected_records
    ]
    combined_ids = []

    for offset in range(0, 25, 5):
        response = client.get(
            "/history",
            params={"limit": 5, "offset": offset},
        )
        items = _assert_history_response(
            response,
            total=25,
            limit=5,
            offset=offset,
            expected_ids=expected_ids[offset : offset + 5],
        )
        combined_ids.extend(item["id"] for item in items)

    assert combined_ids == expected_ids
    assert len(combined_ids) == len(set(combined_ids))

    repeated = client.get(
        "/history",
        params={"limit": 5, "offset": 10},
    )
    _assert_history_response(
        repeated,
        total=25,
        limit=5,
        offset=10,
        expected_ids=expected_ids[10:15],
    )


@pytest.mark.parametrize(
    ("params", "expected_parameters"),
    [
        pytest.param({"limit": 0}, {"limit"}, id="limit-zero"),
        pytest.param({"limit": -1}, {"limit"}, id="limit-negative"),
        pytest.param({"limit": 101}, {"limit"}, id="limit-too-large"),
        pytest.param({"limit": "abc"}, {"limit"}, id="limit-not-int"),
        pytest.param({"limit": "1.5"}, {"limit"}, id="limit-float"),
        pytest.param({"limit": ""}, {"limit"}, id="limit-empty"),
        pytest.param({"offset": -1}, {"offset"}, id="offset-negative"),
        pytest.param({"offset": "abc"}, {"offset"}, id="offset-not-int"),
        pytest.param({"offset": "1.5"}, {"offset"}, id="offset-float"),
        pytest.param({"offset": ""}, {"offset"}, id="offset-empty"),
        pytest.param(
            {"limit": "abc", "offset": -1},
            {"limit", "offset"},
            id="invalid-limit-and-offset",
        ),
    ],
)
def test_invalid_pagination_parameters_return_422_without_changes(
    client,
    db_connection: Connection,
    params: dict[str, Any],
    expected_parameters: set[str],
) -> None:
    """Verify invalid query parameters create no database changes."""
    before_count = _record_count(db_connection)
    before_snapshot = _snapshot_records(db_connection)

    response = client.get("/history", params=params)

    _assert_query_error(response, expected_parameters)
    assert _record_count(db_connection) == before_count
    assert _snapshot_records(db_connection) == before_snapshot
    assert db_connection.in_transaction()


def test_history_is_read_only_and_does_not_commit(
    client,
    db_connection: Connection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify history retrieval leaves data and transaction unchanged."""
    records = _insert_controlled_records(db_connection, 3)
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

    response = client.get("/history")

    _assert_history_response(
        response,
        total=3,
        limit=10,
        offset=0,
        expected_ids=[record["id"] for record in records],
    )
    assert commit_calls == []
    assert _snapshot_records(db_connection) == before_snapshot
    assert db_connection.in_transaction()
