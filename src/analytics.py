"""Session-only operational analytics; complaint text is intentionally omitted."""

import pandas as pd


def history_frame(history: list[dict]) -> pd.DataFrame:
    columns = ["category", "confidence", "priority", "sentiment"]
    return pd.DataFrame(history, columns=columns)


def summary(history: list[dict]) -> dict:
    frame = history_frame(history)
    if frame.empty:
        return {"count": 0, "categories": 0, "mean_confidence": None, "high_priority": 0}
    return {
        "count": int(len(frame)),
        "categories": int(frame["category"].nunique()),
        "mean_confidence": float(frame["confidence"].mean()),
        "high_priority": int((frame["priority"] == "High").sum()),
    }
