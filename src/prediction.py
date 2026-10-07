"""Load the supplied model and produce predictions with linear-model evidence."""

from pathlib import Path

import numpy as np
import pickle

from .intelligence import priority, sentiment
from .preprocessing import analyze_text, clean_for_model

ROOT = Path(__file__).resolve().parents[1]


def load_artifacts():
    with (ROOT / "complaint_classifier.pkl").open("rb") as model_file:
        pipeline = pickle.load(model_file)
    with (ROOT / "label_encoder.pkl").open("rb") as encoder_file:
        label_encoder = pickle.load(encoder_file)
    return pipeline, label_encoder


def explain_linear_prediction(pipeline, label_encoder, vectorized, predicted_index: int) -> dict:
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = vectorizer.get_feature_names_out()
    scores = classifier.decision_function(vectorized)[0]
    runner_up = int(np.argsort(scores)[-2])
    difference = classifier.coef_[predicted_index] - classifier.coef_[runner_up]
    contributions = vectorized.multiply(difference).toarray().ravel()
    active = vectorized.indices
    pairs = [(feature_names[index], float(contributions[index])) for index in active]
    pairs.sort(key=lambda item: item[1], reverse=True)
    return {
        "runner_up": label_encoder.inverse_transform([runner_up])[0],
        "decision_gap": float(scores[predicted_index] - scores[runner_up]),
        "supporting_terms": [(term, value) for term, value in pairs if value > 0][:8],
        "opposing_terms": sorted((item for item in pairs if item[1] < 0), key=lambda item: item[1])[:5],
    }


def analyze_complaint(text: str, pipeline, label_encoder) -> dict:
    if not text or not text.strip():
        raise ValueError("Enter a complaint before analysis.")
    linguistic = analyze_text(text)
    if len(linguistic["filtered_tokens"]) < 3:
        raise ValueError("Please enter a little more detail (at least three meaningful words).")

    vectorizer = pipeline.named_steps["tfidf"]
    model_text = clean_for_model(text)
    vectorized = vectorizer.transform([model_text])
    probabilities = pipeline.named_steps["classifier"].predict_proba(vectorized)[0]
    predicted_index = int(np.argmax(probabilities))
    predicted_category = label_encoder.inverse_transform([predicted_index])[0]
    feature_names = vectorizer.get_feature_names_out()
    tfidf_row = vectorized.tocsr()
    active_terms = sorted(
        ((feature_names[index], float(value)) for index, value in zip(tfidf_row.indices, tfidf_row.data)),
        key=lambda item: item[1], reverse=True,
    )[:10]
    class_probabilities = [
        {"category": label_encoder.inverse_transform([index])[0], "probability": float(probability)}
        for index, probability in enumerate(probabilities)
    ]
    class_probabilities.sort(key=lambda item: item["probability"], reverse=True)

    return {
        "category": predicted_category,
        "confidence": float(probabilities[predicted_index]),
        "probabilities": class_probabilities,
        "model_text": model_text,
        "explanation": explain_linear_prediction(pipeline, label_encoder, vectorized, predicted_index),
        "tfidf_terms": active_terms,
        "linguistic": linguistic,
        "sentiment": sentiment(text),
        "priority": priority(text),
    }
