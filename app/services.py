"""Sentiment analysis business logic."""

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sentiment_analyzer = SentimentIntensityAnalyzer()


def analyze_sentiment(text: str) -> dict[str, str | float]:
    """Analyze text with VADER and return its sentiment and four scores."""
    scores = sentiment_analyzer.polarity_scores(text)
    compound_score = scores["compound"]

    if compound_score >= 0.05:
        sentiment = "positive"
    elif compound_score <= -0.05:
        sentiment = "negative"
    else:
        sentiment = "neutral"

    return {
        "sentiment": sentiment,
        "compound_score": compound_score,
        "positive_score": scores["pos"],
        "negative_score": scores["neg"],
        "neutral_score": scores["neu"],
    }
