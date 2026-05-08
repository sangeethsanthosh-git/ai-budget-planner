from __future__ import annotations

from typing import Any


def predict_with_fallback(monthly_series: list[dict[str, Any]]) -> dict[str, Any]:
    if len(monthly_series) < 3:
        return {
            "success": False,
            "prediction": None,
            "method": "Fallback",
            "model_name": "Average of last 3 months",
            "message": "Not enough data for prediction.",
            "metrics": {"mae": None, "rmse": None, "r2": None},
        }

    recent_totals = [float(item["total"]) for item in monthly_series[-3:]]
    prediction = sum(recent_totals) / 3
    return {
        "success": True,
        "prediction": round(prediction, 2),
        "method": "Fallback",
        "model_name": "Average of last 3 months",
        "message": "Fallback forecast used the average of the last 3 months.",
        "metrics": {"mae": None, "rmse": None, "r2": None},
    }
