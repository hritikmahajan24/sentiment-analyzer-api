"""Database integration tests for isolated PostgreSQL fixtures."""

from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from conftest import (
    _create_test_schema,
    _guard_default_engine_connection,
    validate_test_config,
)
from sqlalchemy import event, func, inspect, select, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import Session

from app.models import SentimentRecord


@pytest.mark.unit
def test_default_application_engine_connection_is_blocked() -> None:
    """Verify the default engine fails before the database driver is called."""
    from app.database import engine as default_engine

    assert event.contains(
        default_engine,
        "do_connect",
        _guard_default_engine_connection,
    )

    with (
        patch("psycopg.connect") as driver_connect,
        pytest.raises(RuntimeError, match="default database engine"),
    ):
        default_engine.connect()

    driver_connect.assert_not_called()


@pytest.mark.unit
def test_incorrect_identity_is_rejected_before_table_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify schema creation cannot run on an incorrect identity."""
    fake_engine = MagicMock()
    fake_connection = fake_engine.begin.return_value.__enter__.return_value
    identity_result = MagicMock()
    identity_result.one.return_value = (
        "sentiment_db",
        "sentiment_user",
        "public",
    )
    fake_connection.execute.return_value = identity_result

    table_create = MagicMock()
    monkeypatch.setattr(
        SentimentRecord.__table__,
        "create",
        table_create,
    )

    config = {
        "DB_HOST": "localhost",
        "DB_PORT": "5432",
        "DB_NAME": "sentiment_test_db",
        "DB_USER": "sentiment_test_user",
        "DB_PASSWORD": "synthetic-password",
    }

    with pytest.raises(RuntimeError, match="identity"):
        _create_test_schema(fake_engine, config)

    table_create.assert_not_called()


@pytest.mark.database
def test_test_database_identity(db_connection: Connection) -> None:
    """Verify the test connection uses the expected database."""
    identity = db_connection.execute(
        text("SELECT current_database(), current_user, current_schema()")
    ).one()
    assert identity[0] == "sentiment_test_db"
    assert identity[2] == "public"


@pytest.mark.database
def test_test_database_user(db_connection: Connection) -> None:
    """Verify the test connection uses the dedicated test user."""
    current_user = db_connection.execute(
        text("SELECT current_user")
    ).scalar_one()
    assert current_user == "sentiment_test_user"


@pytest.mark.database
def test_sentiment_records_table_exists(test_engine: Engine) -> None:
    """Verify the SentimentRecord table is available in the test database."""
    inspector = inspect(test_engine)
    assert inspector.has_table("sentiment_records", schema="public")


@pytest.mark.database
def test_database_session_functionality(db_session: Session) -> None:
    """Verify the test session can execute a simple SQL query."""
    result = db_session.execute(text("SELECT 1")).scalar_one()
    assert result == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "unsafe_values",
    [
        {"DB_HOST": "127.0.0.1"},
        {"DB_PORT": "5433"},
        {"DB_NAME": "sentiment_db"},
        {"DB_USER": "sentiment_user"},
        {"DB_PASSWORD": ""},
        {"DB_PASSWORD": None},
    ],
)
def test_unsafe_test_config_is_rejected(
    unsafe_values: dict[str, str | None],
) -> None:
    """Verify unsafe synthetic test configuration is rejected."""
    safe_values = {
        "DB_HOST": "localhost",
        "DB_PORT": "5432",
        "DB_NAME": "sentiment_test_db",
        "DB_USER": "sentiment_test_user",
        "DB_PASSWORD": "synthetic-password",
    }
    safe_values.update(unsafe_values)

    with pytest.raises(RuntimeError):
        validate_test_config(safe_values)


@pytest.mark.api
@pytest.mark.integration
@pytest.mark.database
def test_post_analyze_and_retrieve(
    client,
    db_connection: Connection,
    db_session: Session,
) -> None:
    """Verify POST persistence and retrieval inside the outer transaction."""
    review_text = f"pytest isolation {uuid4().hex}"
    create_response = client.post("/analyze", json={"text": review_text})

    assert create_response.status_code == 201
    created_record = create_response.json()
    record_id = created_record["id"]

    retrieve_response = client.get(f"/history/{record_id}")
    assert retrieve_response.status_code == 200
    assert retrieve_response.json()["text"] == review_text

    db_session.expire_all()
    persisted_record = db_session.get(SentimentRecord, record_id)
    assert persisted_record is not None
    assert db_connection.in_transaction()


@pytest.mark.database
def test_outer_transaction_rollback_is_visible_to_independent_connection(
    test_engine: Engine,
) -> None:
    """Verify application commits do not persist after outer rollback."""
    from app.crud import create_sentiment_record
    review_text = f"pytest rollback {uuid4().hex}"
    analysis = {
        "sentiment": "positive",
        "compound_score": 0.6696,
        "positive_score": 0.6,
        "negative_score": 0.0,
        "neutral_score": 0.4,
    }

    with test_engine.connect() as connection:
        outer_transaction = connection.begin()
        session = Session(
            bind=connection,
            autoflush=False,
            join_transaction_mode="create_savepoint",
        )
        try:
            create_sentiment_record(session, review_text, analysis)
            session.commit()
            assert connection.in_transaction()
        finally:
            session.close()
            outer_transaction.rollback()

    with test_engine.connect() as independent_connection:
        statement = (
            select(func.count())
            .select_from(SentimentRecord)
            .where(SentimentRecord.text == review_text)
        )
        count = independent_connection.execute(statement).scalar_one()
        assert count == 0
