"""SQLAlchemy database model for sentiment analysis records."""

from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, Float, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class SentimentRecord(Base):
    """A saved sentiment analysis result."""

    __tablename__ = "sentiment_records"
    __table_args__ = (
        CheckConstraint(
            "char_length(text) BETWEEN 1 AND 5000",
            name="ck_sentiment_records_text_length",
        ),
        CheckConstraint(
            "text ~ '[^[:space:]]'",
            name="ck_sentiment_records_text_not_whitespace",
        ),
        CheckConstraint(
            "sentiment IN ('positive', 'negative', 'neutral')",
            name="ck_sentiment_records_valid_sentiment",
        ),
        CheckConstraint(
            "compound_score BETWEEN -1.0 AND 1.0",
            name="ck_sentiment_records_compound_score_range",
        ),
        CheckConstraint(
            "positive_score BETWEEN 0.0 AND 1.0",
            name="ck_sentiment_records_positive_score_range",
        ),
        CheckConstraint(
            "negative_score BETWEEN 0.0 AND 1.0",
            name="ck_sentiment_records_negative_score_range",
        ),
        CheckConstraint(
            "neutral_score BETWEEN 0.0 AND 1.0",
            name="ck_sentiment_records_neutral_score_range",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )
    text: Mapped[str] = mapped_column(Text, nullable=False)
    sentiment: Mapped[str] = mapped_column(String(10), nullable=False)
    compound_score: Mapped[float] = mapped_column(Float, nullable=False)
    positive_score: Mapped[float] = mapped_column(Float, nullable=False)
    negative_score: Mapped[float] = mapped_column(Float, nullable=False)
    neutral_score: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
