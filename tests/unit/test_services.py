"""Unit tests for sentiment analysis service behavior."""

import math

import pytest

from app import services

pytestmark = pytest.mark.unit

EXPECTED_RESULT_KEYS = {
    "sentiment",
    "compound_score",
    "positive_score",
    "negative_score",
    "neutral_score",
}
VALID_SENTIMENTS = {"positive", "negative", "neutral"}


@pytest.mark.parametrize(
    ("text", "expected_sentiment"),
    [
        ("I love this product!", "positive"),
        ("This is absolutely amazing!", "positive"),
        ("Excellent service and wonderful experience.", "positive"),
        ("I hate this product!", "negative"),
        ("This is terrible and disappointing.", "negative"),
        ("Worst experience ever.", "negative"),
        ("The book is on the table.", "neutral"),
        ("The meeting is scheduled for Monday.", "neutral"),
        ("The package contains three items.", "neutral"),
    ],
)
def test_real_vader_classifies_unambiguous_text(
    text: str,
    expected_sentiment: str,
) -> None:
    """Verify real VADER behavior for clear positive, negative, and neutral text."""
    result = services.analyze_sentiment(text)
    assert result["sentiment"] == expected_sentiment


def test_analyze_sentiment_returns_expected_structure() -> None:
    """Verify the result is a dictionary with the exact service contract."""
    result = services.analyze_sentiment("I love this product!")

    assert isinstance(result, dict)
    assert set(result) == EXPECTED_RESULT_KEYS
    assert result["sentiment"] in VALID_SENTIMENTS

    for field_name in (
        "compound_score",
        "positive_score",
        "negative_score",
        "neutral_score",
    ):
        assert type(result[field_name]) is float


@pytest.mark.parametrize(
    "text",
    [
        "I love this product!",
        "I hate this product!",
        "The package contains three items.",
        "The product is good but the delivery was terrible.",
    ],
)
def test_real_vader_scores_are_finite_and_in_valid_ranges(text: str) -> None:
    """Verify every VADER score is finite and within its documented range."""
    result = services.analyze_sentiment(text)

    assert -1.0 <= result["compound_score"] <= 1.0
    assert 0.0 <= result["positive_score"] <= 1.0
    assert 0.0 <= result["negative_score"] <= 1.0
    assert 0.0 <= result["neutral_score"] <= 1.0

    for field_name in (
        "compound_score",
        "positive_score",
        "negative_score",
        "neutral_score",
    ):
        assert math.isfinite(result[field_name])


@pytest.mark.parametrize(
    "text",
    [
        "I love this product!",
        "This is absolutely amazing!",
        "I hate this product!",
        "This is terrible and disappointing.",
        "The book is on the table.",
        "The meeting is scheduled for Monday.",
    ],
)
def test_component_scores_approximately_sum_to_one(text: str) -> None:
    """Verify VADER component scores approximately sum to one."""
    result = services.analyze_sentiment(text)
    component_sum = (
        result["positive_score"]
        + result["negative_score"]
        + result["neutral_score"]
    )
    assert component_sum == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize(
    ("compound_score", "expected_sentiment"),
    [
        (1.0000, "positive"),
        (0.5000, "positive"),
        (0.0501, "positive"),
        (0.0500, "positive"),
        (0.0499, "neutral"),
        (0.0000, "neutral"),
        (-0.0499, "neutral"),
        (-0.0500, "negative"),
        (-0.0501, "negative"),
        (-0.5000, "negative"),
        (-1.0000, "negative"),
    ],
)
def test_exact_sentiment_threshold_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    compound_score: float,
    expected_sentiment: str,
) -> None:
    """Verify exact application classification thresholds."""
    vader_scores = {
        "neg": 0.1,
        "neu": 0.2,
        "pos": 0.7,
        "compound": compound_score,
    }
    monkeypatch.setattr(
        services.sentiment_analyzer,
        "polarity_scores",
        lambda _: vader_scores,
    )

    result = services.analyze_sentiment("controlled input")

    assert result["sentiment"] == expected_sentiment


def test_vader_scores_are_mapped_to_correct_response_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every VADER score is mapped without swapping values."""
    vader_scores = {
        "neg": 0.11,
        "neu": 0.22,
        "pos": 0.67,
        "compound": 0.56,
    }
    monkeypatch.setattr(
        services.sentiment_analyzer,
        "polarity_scores",
        lambda _: vader_scores,
    )

    result = services.analyze_sentiment("controlled input")

    assert result == {
        "sentiment": "positive",
        "compound_score": 0.56,
        "positive_score": 0.67,
        "negative_score": 0.11,
        "neutral_score": 0.22,
    }


def test_repeated_calls_with_identical_input_are_deterministic() -> None:
    """Verify identical input produces identical output."""
    text = "I love this product!"
    first_result = services.analyze_sentiment(text)
    second_result = services.analyze_sentiment(text)

    assert first_result == second_result


def test_uppercase_and_exclamation_marks_increase_positive_strength() -> None:
    """Verify capitalization and punctuation increase positive intensity."""
    normal_result = services.analyze_sentiment("I love this product!")
    emphasized_result = services.analyze_sentiment(
        "I LOVE this product!!!"
    )

    assert emphasized_result["sentiment"] == "positive"
    assert emphasized_result["compound_score"] > normal_result["compound_score"]


@pytest.mark.parametrize(
    ("text", "expected_sentiment"),
    [
        ("I do not love this product.", "negative"),
        ("This is not terrible.", "positive"),
    ],
)
def test_negation_changes_sentiment(
    text: str,
    expected_sentiment: str,
) -> None:
    """Verify VADER applies negation to positive and negative words."""
    result = services.analyze_sentiment(text)
    assert result["sentiment"] == expected_sentiment


def test_mixed_sentiment_is_classified_from_overall_vader_score() -> None:
    """Verify mixed text uses the overall VADER compound score."""
    result = services.analyze_sentiment(
        "The product is good but the delivery was terrible."
    )
    assert result["sentiment"] == "negative"


def test_emoji_can_strengthen_positive_sentiment() -> None:
    """Verify a Unicode emoji can strengthen a positive result."""
    emoji = chr(128522)
    result = services.analyze_sentiment(
        f"I love this product! {emoji}"
    )
    assert result["sentiment"] == "positive"
    assert result["compound_score"] > 0.8
