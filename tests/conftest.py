"""Pytest fixtures for isolated PostgreSQL and FastAPI integration tests."""

import importlib
import os
from collections.abc import Generator, Mapping
from pathlib import Path

import pytest
from dotenv import dotenv_values
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import URL, Connection, Engine
from sqlalchemy.orm import Session

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_ENV_FILE = PROJECT_ROOT / ".env.test"

INERT_DATABASE_ENVIRONMENT = {
    "DB_HOST": "localhost",
    "DB_PORT": "5432",
    "DB_NAME": "sentiment_inert_db",
    "DB_USER": "sentiment_inert_user",
    "DB_PASSWORD": "inert-placeholder",
}

for _name, _value in INERT_DATABASE_ENVIRONMENT.items():
    os.environ[_name] = _value


def _guard_default_engine_connection(
    _dialect,
    _connection_record,
    _cargs,
    _cparams,
) -> None:
    """Reject every connection attempt through the application engine."""
    raise RuntimeError(
        "The application default database engine is blocked during Pytest."
    )


default_engine = importlib.import_module("app.database").engine


if not event.contains(
    default_engine,
    "do_connect",
    _guard_default_engine_connection,
):
    event.listen(
        default_engine,
        "do_connect",
        _guard_default_engine_connection,
    )


def validate_test_config(values: Mapping[str, str | None]) -> dict[str, str]:
    """Validate exact test database configuration without exposing values."""
    required_names = ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD")
    missing_names = [
        name
        for name in required_names
        if not values.get(name) or not values[name].strip()
    ]
    if missing_names:
        raise RuntimeError(
            "Test database configuration is missing required values."
        )

    if values["DB_HOST"] != "localhost":
        raise RuntimeError("Test database host is not localhost.")
    if values["DB_PORT"] != "5432":
        raise RuntimeError("Test database port is not 5432.")
    if values["DB_NAME"] != "sentiment_test_db":
        raise RuntimeError("Test database name is not sentiment_test_db.")
    if values["DB_USER"] != "sentiment_test_user":
        raise RuntimeError("Test database user is not sentiment_test_user.")

    return {
        "DB_HOST": values["DB_HOST"],
        "DB_PORT": values["DB_PORT"],
        "DB_NAME": values["DB_NAME"],
        "DB_USER": values["DB_USER"],
        "DB_PASSWORD": values["DB_PASSWORD"],
    }


def _load_test_config() -> dict[str, str]:
    """Load .env.test explicitly and reject unsafe configuration."""
    values = dotenv_values(TEST_ENV_FILE, interpolate=False)
    return validate_test_config(values)


def _verify_test_database_identity(
    connection: Connection,
    config: Mapping[str, str],
) -> None:
    """Require the exact test database, user, and public schema."""
    identity = connection.execute(
        text(
            "SELECT current_database(), current_user, current_schema()"
        )
    ).one()

    if (
        identity[0] != config["DB_NAME"]
        or identity[1] != config["DB_USER"]
        or identity[2] != "public"
    ):
        raise RuntimeError(
            "Test database identity does not match the required test database."
        )


def _create_test_schema(
    engine: Engine,
    config: Mapping[str, str],
) -> None:
    """Verify identity and create the table on one test connection."""
    from app.models import SentimentRecord

    with engine.begin() as connection:
        _verify_test_database_identity(connection, config)
        SentimentRecord.__table__.create(connection, checkfirst=True)


@pytest.fixture(scope="session")
def test_engine() -> Generator[Engine, None, None]:
    """Create and dispose a separately configured test database engine."""
    config = _load_test_config()
    test_url = URL.create(
        drivername="postgresql+psycopg",
        username=config["DB_USER"],
        password=config["DB_PASSWORD"],
        host=config["DB_HOST"],
        port=int(config["DB_PORT"]),
        database=config["DB_NAME"],
    )
    engine = create_engine(
        test_url,
        pool_pre_ping=True,
        hide_parameters=True,
    )

    try:
        _create_test_schema(engine, config)
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def db_connection(test_engine: Engine) -> Generator[Connection, None, None]:
    """Provide a connection inside a rollback-only outer transaction."""
    connection = test_engine.connect()
    outer_transaction = connection.begin()

    try:
        config = _load_test_config()
        _verify_test_database_identity(connection, config)
        yield connection
    finally:
        try:
            if not outer_transaction.is_active:
                raise RuntimeError(
                    "Test outer transaction unexpectedly terminated."
                )
            outer_transaction.rollback()
        finally:
            connection.close()


@pytest.fixture
def db_session(db_connection: Connection) -> Generator[Session, None, None]:
    """Provide a session that preserves the outer test transaction."""
    session = Session(
        bind=db_connection,
        autoflush=False,
        join_transaction_mode="create_savepoint",
    )
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client(db_connection: Connection):
    """Provide a FastAPI TestClient with a per-request test session."""
    from fastapi.testclient import TestClient

    from app.database import get_db
    from app.main import app

    missing = object()
    previous_override = app.dependency_overrides.get(get_db, missing)

    def override_get_db() -> Generator[Session, None, None]:
        session = Session(
            bind=db_connection,
            autoflush=False,
            join_transaction_mode="create_savepoint",
        )
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        if previous_override is missing:
            app.dependency_overrides.pop(get_db, None)
        else:
            app.dependency_overrides[get_db] = previous_override
