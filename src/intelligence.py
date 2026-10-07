"""Sentiment and priority signals. These are transparent lexicon/rule systems."""

from nltk.sentiment import SentimentIntensityAnalyzer

from .preprocessing import ensure_nltk_resources


def sentiment(text: str) -> dict:
    ensure_nltk_resources()
    scores = SentimentIntensityAnalyzer().polarity_scores(text)
    compound = scores["compound"]
    label = "Positive" if compound >= 0.05 else "Negative" if compound <= -0.05 else "Neutral"
    return {"label": label, "compound": compound, "scores": scores, "method": "VADER sentiment lexicon"}


PRIORITY_RULES = {
    "high": [
        "fraud", "unauthorized", "unrecognized", "do not recognize", "don't recognize",
        "stolen", "hacked", "identity theft", "account takeover", "money stolen",
        "account blocked", "locked out",
    ],
    "medium": [
        "charged twice", "double charged", "money deducted", "deducted", "transaction failed",
        "failed transaction", "refund", "overdraft", "late fee", "interest charge", "dispute",
    ],
}


def priority(text: str) -> dict:
    lowered = text.casefold()
    matched_high = [term for term in PRIORITY_RULES["high"] if term in lowered]
    matched_medium = [term for term in PRIORITY_RULES["medium"] if term in lowered]
    score = min(100, 25 + 42 * bool(matched_high) + 18 * bool(matched_medium) + 8 * (len(matched_high) > 1))
    level = "High" if score >= 65 else "Medium" if score >= 40 else "Low"
    evidence = matched_high + matched_medium
    return {
        "level": level,
        "score": score,
        "matched_terms": evidence,
        "method": "Transparent keyword rules; this is not an ML risk prediction.",
    }
