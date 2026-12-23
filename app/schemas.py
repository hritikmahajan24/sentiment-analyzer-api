"""Pydantic request and response schemas for the sentiment API."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator


class SentimentRequest(BaseModel):
    """Validate text submitted for sentiment analysis."""

    text: StrictStr = Field(min_length=1, max_length=5000)

    @field_validator("text")
    @classmethod
    def reject_whitespace_only_text(cls, text: str) -> str:
        """Reject text that contains no visible characters."""
        if not text.strip():
            raise ValueError("text cannot contain only whitespace")
        return text


class SentimentResponse(BaseModel):
    """Describe the sentiment analysis returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    text: str
    sentiment: Literal["positive", "negative", "neutral"]
    compound_score: float = Field(ge=-1.0, le=1.0)
    positive_score: float = Field(ge=0.0, le=1.0)
    negative_score: float = Field(ge=0.0, le=1.0)
    neutral_score: float = Field(ge=0.0, le=1.0)
    created_at: datetime


class HistoryResponse(BaseModel):
    """Describe one paginated page of sentiment history."""

    total: int
    limit: int
    offset: int
    items: list[SentimentResponse]


class StatsResponse(BaseModel):
    """Describe aggregate sentiment statistics."""

    total_reviews: int = Field(ge=0)
    positive_count: int = Field(ge=0)
    negative_count: int = Field(ge=0)
    neutral_count: int = Field(ge=0)
    average_compound_score: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
    )
