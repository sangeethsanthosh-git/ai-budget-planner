from __future__ import annotations

from typing import Any

from utils import calculate_metrics

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression

    SKLEARN_AVAILABLE = True
except Exception:
    LinearRegression = None
    RandomForestRegressor = None
    SKLEARN_AVAILABLE = False


MIN_MONTHS_FOR_ML = 3


def build_training_dataset(monthly_series: list[dict[str, Any]]) -> tuple[list[list[float]], list[float]]:
    features = [[float(index + 1)] for index in range(len(monthly_series))]
    targets = [float(item["total"]) for item in monthly_series]
    return features, targets


def evaluate_model(name: str, model: Any, monthly_series: list[dict[str, Any]]) -> dict[str, Any]:
    features, targets = build_training_dataset(monthly_series)
    if len(features) < MIN_MONTHS_FOR_ML:
        return {
            "success": False,
            "name": name,
            "family": "ML",
            "message": "Insufficient monthly samples for reliable ML training.",
        }

    test_size = 1 if len(features) <= 4 else max(1, len(features) // 3)
    train_size = len(features) - test_size
    if train_size < 2 or test_size < 1:
        return {
            "success": False,
            "name": name,
            "family": "ML",
            "message": "Insufficient monthly samples for reliable ML training.",
        }

    train_x = features[:train_size]
    train_y = targets[:train_size]
    test_x = features[train_size:]
    test_y = targets[train_size:]

    try:
        model.fit(train_x, train_y)
        predictions = [max(float(value), 0.0) for value in model.predict(test_x)]
        metrics = calculate_metrics(test_y, predictions)

        model.fit(features, targets)
        next_input = [[float(len(monthly_series) + 1)]]
        next_prediction = max(float(model.predict(next_input)[0]), 0.0)
    except Exception as exc:
        return {
            "success": False,
            "name": name,
            "family": "ML",
            "message": f"{name} failed safely: {exc}",
        }

    return {
        "success": True,
        "name": name,
        "family": "ML",
        "prediction": round(next_prediction, 2),
        "metrics": metrics,
        "message": f"{name} trained successfully.",
    }


def run_ml_models(monthly_series: list[dict[str, Any]]) -> dict[str, Any]:
    response = {
        "success": False,
        "models": [],
        "best_model": None,
        "message": "",
    }

    if not SKLEARN_AVAILABLE:
        response["message"] = "Scikit-learn not available. Using fallback forecasting."
        return response

    if len(monthly_series) < MIN_MONTHS_FOR_ML:
        response["message"] = "ML skipped because fewer than 3 months of expense history are available."
        return response

    candidate_models = [
        ("Linear Regression", LinearRegression()),
        ("Random Forest Regressor", RandomForestRegressor(n_estimators=150, random_state=42)),
    ]

    for name, model in candidate_models:
        result = evaluate_model(name, model, monthly_series)
        if result.get("success"):
            response["models"].append(result)

    if not response["models"]:
        response["message"] = "ML models were unavailable or failed safely."
        return response

    best_model = min(
        response["models"],
        key=lambda item: (
            item["metrics"].get("mae") is None,
            item["metrics"].get("mae") if item["metrics"].get("mae") is not None else float("inf"),
        ),
    )
    response["best_model"] = best_model
    response["success"] = True
    response["message"] = f"Best ML model selected: {best_model['name']}."
    return response
