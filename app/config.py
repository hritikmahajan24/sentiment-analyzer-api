"""Load and validate application configuration from environment variables."""

from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    db_host: str
    db_port: int = Field(ge=1, le=65535)
    db_name: str
    db_user: str
    db_password: SecretStr

    model_config = SettingsConfigDict(
    env_file=PROJECT_ROOT / ".env",
    env_file_encoding="utf-8",
    extra="ignore",
    hide_input_in_errors=True,
    )

    @field_validator("db_password")
    @classmethod
    def require_database_password(cls, password: SecretStr) -> SecretStr:
        """Reject an empty database password."""
        if password.get_secret_value() == "":
            raise ValueError("DB_PASSWORD cannot be empty")
        return password

    def database_url(self) -> URL:
        """Build a SQLAlchemy URL without exposing the password."""
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.db_user,
            password=self.db_password.get_secret_value(),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )


settings = Settings()
