"""Unit tests for Pydantic request and response schemas."""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.schemas import (
    HistoryResponse,
    SentimentRequest,
    SentimentResponse,
    StatsResponse,
)

pytestmark = pytest.mark.unit

FIXED_DATETIME = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def valid_response_payload() -> dict[str, object]:
    """Return a reusable valid SentimentResponse payload."""
    return {
        "id": 1,
        "text": "I love this product!",
        "sentiment": "positive",
        "compound_score": 0.6696,
        "positive_score": 0.6,
        "negative_score": 0.0,
        "neutral_score": 0.4,
        "created_at": FIXED_DATETIME,
    }


def assert_validation_error(
    model,
    payload: object,
    field_path: tuple[str | int, ...],
    error_type: str,
) -> None:
    """Assert a validation error has the expected location and type."""
    with pytest.raises(ValidationError) as error:
        model.model_validate(payload)

    matching_errors = [
        item
        for item in error.value.errors()
        if item["loc"] == field_path and item["type"] == error_type
    ]
    assert matching_errors


@pytest.mark.parametrize(
    "text",
    [
        "I love this product!",
        "A",
        "x" * 5000,
        "こんにちは",
        "I love this product! 😊",
        "Line one\nLine two",
        "I love this product?!",
        "  I love this product!  ",
    ],
)
def test_sentiment_request_accepts_valid_text(text: str) -> None:
    """Verify valid visible text is accepted and preserved."""
    request = SentimentRequest.model_validate({"text": text})
    assert request.text == text


@pytest.mark.parametrize(
    ("text", "error_type"),
    [
        ("", "string_too_short"),
        ("   ", "value_error"),
        ("\t", "value_error"),
        ("\n", "value_error"),
        (" \t\n ", "value_error"),
        (None, "string_type"),
        (123, "string_type"),
        (1.5, "string_type"),
        (True, "string_type"),
        ([], "string_type"),
        ({}, "string_type"),
        (b"bytes", "string_type"),
    ],
)
def test_sentiment_request_rejects_invalid_text(
    text: object,
    error_type: str,
) -> None:
    """Verify invalid text types and whitespace-only values are rejected."""
    assert_validation_error(
        SentimentRequest,
        {"text": text},
        ("text",),
        error_type,
    )


def test_sentiment_request_rejects_5001_characters() -> None:
    """Verify the maximum text length is enforced."""
    assert_validation_error(
        SentimentRequest,
        {"text": "x" * 5001},
        ("text",),
        "string_too_long",
    )


def test_sentiment_request_rejects_missing_text() -> None:
    """Verify text is required."""
    assert_validation_error(
        SentimentRequest,
        {},
        ("text",),
        "missing",
    )


@pytest.mark.parametrize(
    "sentiment",
    ["positive", "negative", "neutral"],
)
def test_sentiment_response_accepts_all_sentiment_labels(
    sentiment: str,
) -> None:
    """Verify all three allowed sentiment labels are accepted."""
    payload = valid_response_payload()
    payload["sentiment"] = sentiment
    response = SentimentResponse.model_validate(payload)
    assert response.sentiment == sentiment


@pytest.mark.parametrize(
    "sentiment",
    ["happy", "Positive", "NEGATIVE"],
)
def test_sentiment_response_rejects_invalid_sentiment_labels(
    sentiment: str,
) -> None:
    """Verify unsupported and incorrectly capitalized labels are rejected."""
    payload = valid_response_payload()
    payload["sentiment"] = sentiment
    assert_validation_error(
        SentimentResponse,
        payload,
        ("sentiment",),
        "literal_error",
    )


@pytest.mark.parametrize(
    "compound_score",
    [-1.0, 0.0, 1.0],
)
def test_sentiment_response_accepts_compound_boundaries(
    compound_score: float,
) -> None:
    """Verify valid compound score boundaries are accepted."""
    payload = valid_response_payload()
    payload["compound_score"] = compound_score
    response = SentimentResponse.model_validate(payload)
    assert response.compound_score == compound_score


@pytest.mark.parametrize(
    "compound_score",
    [-1.0001, 1.0001],
)
def test_sentiment_response_rejects_out_of_range_compound_scores(
    compound_score: float,
) -> None:
    """Verify compound scores outside the inclusive range are rejected."""
    payload = valid_response_payload()
    payload["compound_score"] = compound_score
    expected_error = (
        "greater_than_equal"
        if compound_score < -1.0
        else "less_than_equal"
    )
    assert_validation_error(
        SentimentResponse,
        payload,
        ("compound_score",),
        expected_error,
    )


@pytest.mark.parametrize(
    ("field_name", "score"),
    [
        ("positive_score", 0.0),
        ("positive_score", 0.5),
        ("positive_score", 1.0),
        ("negative_score", 0.0),
        ("negative_score", 0.5),
        ("negative_score", 1.0),
        ("neutral_score", 0.0),
        ("neutral_score", 0.5),
        ("neutral_score", 1.0),
    ],
)
def test_sentiment_response_accepts_component_score_boundaries(
    field_name: str,
    score: float,
) -> None:
    """Verify valid component score boundaries are accepted."""
    payload = valid_response_payload()
    payload[field_name] = score
    response = SentimentResponse.model_validate(payload)
    assert getattr(response, field_name) == score


@pytest.mark.parametrize(
    ("field_name", "score"),
    [
        ("positive_score", -0.0001),
        ("positive_score", 1.0001),
        ("negative_score", -0.0001),
        ("negative_score", 1.0001),
        ("neutral_score", -0.0001),
        ("neutral_score", 1.0001),
    ],
)
def test_sentiment_response_rejects_out_of_range_component_scores(
    field_name: str,
    score: float,
) -> None:
    """Verify each component score is independently range checked."""
    payload = valid_response_payload()
    payload[field_name] = score
    expected_error = (
        "greater_than_equal"
        if score < 0.0
        else "less_than_equal"
    )
    assert_validation_error(
        SentimentResponse,
        payload,
        (field_name,),
        expected_error,
    )


@pytest.mark.parametrize(
    ("field_name", "score", "error_type"),
    [
        ("compound_score", float("nan"), "less_than_equal"),
        ("compound_score", float("inf"), "less_than_equal"),
        ("compound_score", float("-inf"), "greater_than_equal"),
        ("positive_score", float("nan"), "less_than_equal"),
        ("positive_score", float("inf"), "less_than_equal"),
        ("positive_score", float("-inf"), "greater_than_equal"),
        ("negative_score", float("nan"), "less_than_equal"),
        ("negative_score", float("inf"), "less_than_equal"),
        ("negative_score", float("-inf"), "greater_than_equal"),
        ("neutral_score", float("nan"), "less_than_equal"),
        ("neutral_score", float("inf"), "less_than_equal"),
        ("neutral_score", float("-inf"), "greater_than_equal"),
    ],
)
def test_sentiment_response_rejects_non_finite_scores(
    field_name: str,
    score: float,
    error_type: str,
) -> None:
    """Verify NaN and infinite values are rejected."""
    payload = valid_response_payload()
    payload[field_name] = score
    assert_validation_error(
        SentimentResponse,
        payload,
        (field_name,),
        error_type,
    )


@pytest.mark.parametrize(
    "field_name",
    [
        "id",
        "text",
        "sentiment",
        "compound_score",
        "positive_score",
        "negative_score",
        "neutral_score",
        "created_at",
    ],
)
def test_sentiment_response_rejects_missing_required_fields(
    field_name: str,
) -> None:
    """Verify every SentimentResponse field is required."""
    payload = valid_response_payload()
    del payload[field_name]
    assert_validation_error(
        SentimentResponse,
        payload,
        (field_name,),
        "missing",
    )


def test_sentiment_response_rejects_invalid_datetime() -> None:
    """Verify created_at must be a valid datetime."""
    payload = valid_response_payload()
    payload["created_at"] = "not-a-datetime"
    assert_validation_error(
        SentimentResponse,
        payload,
        ("created_at",),
        "datetime_from_date_parsing",
    )


def test_sentiment_response_validates_from_object_attributes() -> None:
    """Verify from_attributes=True supports lightweight ORM-like objects."""
    attributes = SimpleNamespace(**valid_response_payload())
    response = SentimentResponse.model_validate(attributes)
    assert response.id == 1
    assert response.text == "I love this product!"
    assert response.created_at == FIXED_DATETIME


def test_sentiment_response_model_dump_and_json_serialization() -> None:
    """Verify Python and JSON-compatible model serialization."""
    response = SentimentResponse.model_validate(valid_response_payload())

    python_dump = response.model_dump()
    json_dump = response.model_dump(mode="json")

    assert python_dump["created_at"] == FIXED_DATETIME
    assert isinstance(json_dump["created_at"], str)
    assert datetime.fromisoformat(json_dump["created_at"]) == FIXED_DATETIME


def test_history_response_accepts_multiple_records() -> None:
    """Verify HistoryResponse validates multiple nested records."""
    first = valid_response_payload()
    second = valid_response_payload()
    second["id"] = 2
    second["sentiment"] = "negative"

    history = HistoryResponse.model_validate(
        {
            "total": 2,
            "limit": 10,
            "offset": 0,
            "items": [first, second],
        }
    )

    assert [item.id for item in history.items] == [1, 2]
    assert history.items[1].sentiment == "negative"


def test_history_response_accepts_empty_history() -> None:
    """Verify an empty items list is valid."""
    history = HistoryResponse.model_validate(
        {
            "total": 0,
            "limit": 10,
            "offset": 0,
            "items": [],
        }
    )
    assert history.items == []


def test_history_response_rejects_invalid_nested_sentiment() -> None:
    """Verify nested SentimentResponse validation is applied."""
    item = valid_response_payload()
    item["sentiment"] = "happy"
    assert_validation_error(
        HistoryResponse,
        {
            "total": 1,
            "limit": 10,
            "offset": 0,
            "items": [item],
        },
        ("items", 0, "sentiment"),
        "literal_error",
    )


def test_history_response_rejects_invalid_items_structure() -> None:
    """Verify items must be a list."""
    assert_validation_error(
        HistoryResponse,
        {
            "total": 1,
            "limit": 10,
            "offset": 0,
            "items": "not-a-list",
        },
        ("items",),
        "list_type",
    )


@pytest.mark.parametrize(
    "field_name",
    ["total", "limit", "offset", "items"],
)
def test_history_response_rejects_missing_required_fields(
    field_name: str,
) -> None:
    """Verify every HistoryResponse field is required."""
    payload = {
        "total": 1,
        "limit": 10,
        "offset": 0,
        "items": [valid_response_payload()],
    }
    del payload[field_name]
    assert_validation_error(
        HistoryResponse,
        payload,
        (field_name,),
        "missing",
    )


def test_history_response_has_no_pagination_range_constraints() -> None:
    """Verify schema-level pagination fields currently accept negative values."""
    history = HistoryResponse.model_validate(
        {
            "total": 1,
            "limit": -1,
            "offset": -1,
            "items": [],
        }
    )
    assert history.limit == -1
    assert history.offset == -1


def test_stats_response_accepts_valid_aggregate_statistics() -> None:
    """Verify valid aggregate statistics are accepted."""
    stats = StatsResponse.model_validate(
        {
            "total_reviews": 3,
            "positive_count": 1,
            "negative_count": 1,
            "neutral_count": 1,
            "average_compound_score": 0.0,
        }
    )
    assert stats.total_reviews == 3
    assert stats.positive_count == 1
    assert stats.negative_count == 1
    assert stats.neutral_count == 1
    assert stats.average_compound_score == 0.0


def test_stats_response_accepts_empty_database_statistics() -> None:
    """Verify an empty database has zero counts and a null average."""
    stats = StatsResponse.model_validate(
        {
            "total_reviews": 0,
            "positive_count": 0,
            "negative_count": 0,
            "neutral_count": 0,
            "average_compound_score": None,
        }
    )
    assert stats.average_compound_score is None


def test_stats_response_average_defaults_to_none() -> None:
    """Verify average_compound_score defaults to None."""
    stats = StatsResponse.model_validate(
        {
            "total_reviews": 0,
            "positive_count": 0,
            "negative_count": 0,
            "neutral_count": 0,
        }
    )
    assert stats.average_compound_score is None
    assert "average_compound_score" not in stats.model_fields_set


@pytest.mark.parametrize(
    "field_name",
    [
        "total_reviews",
        "positive_count",
        "negative_count",
        "neutral_count",
    ],
)
def test_stats_response_rejects_negative_counts(field_name: str) -> None:
    """Verify every count field rejects negative values."""
    payload = {
        "total_reviews": 0,
        "positive_count": 0,
        "negative_count": 0,
        "neutral_count": 0,
    }
    payload[field_name] = -1
    assert_validation_error(
        StatsResponse,
        payload,
        (field_name,),
        "greater_than_equal",
    )


@pytest.mark.parametrize(
    "average",
    [-1.0, 0.0, 1.0],
)
def test_stats_response_accepts_average_boundaries(average: float) -> None:
    """Verify valid average compound score boundaries are accepted."""
    payload = {
        "total_reviews": 1,
        "positive_count": 1,
        "negative_count": 0,
        "neutral_count": 0,
        "average_compound_score": average,
    }
    stats = StatsResponse.model_validate(payload)
    assert stats.average_compound_score == average


@pytest.mark.parametrize(
    ("average", "error_type"),
    [
        (-1.0001, "greater_than_equal"),
        (1.0001, "less_than_equal"),
        (float("nan"), "less_than_equal"),
        (float("inf"), "less_than_equal"),
        (float("-inf"), "greater_than_equal"),
    ],
)
def test_stats_response_rejects_invalid_average_scores(
    average: float,
    error_type: str,
) -> None:
    """Verify average values outside the allowed range are rejected."""
    payload = {
        "total_reviews": 1,
        "positive_count": 1,
        "negative_count": 0,
        "neutral_count": 0,
        "average_compound_score": average,
    }
    assert_validation_error(
        StatsResponse,
        payload,
        ("average_compound_score",),
        error_type,
    )


def test_stats_response_does_not_cross_validate_count_totals() -> None:
    """Verify current schema does not require counts to sum to total_reviews."""
    stats = StatsResponse.model_validate(
        {
            "total_reviews": 10,
            "positive_count": 0,
            "negative_count": 0,
            "neutral_count": 0,
            "average_compound_score": None,
        }
    )
    assert stats.total_reviews == 10
