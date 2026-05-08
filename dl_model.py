from __future__ import annotations

import os
from typing import Any

from utils import calculate_metrics

try:
    import numpy as np
except Exception:
    np = None

try:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    import tensorflow as tf

    tf.get_logger().setLevel("ERROR")
    DL_AVAILABLE = True
except Exception:
    tf = None
    DL_AVAILABLE = False


WINDOW_SIZE = 3
MIN_MONTHS_FOR_DL = 8


def run_lstm_forecast(monthly_series: list[dict[str, Any]]) -> dict[str, Any]:
    default_result = {
        "success": False,
        "name": "LSTM",
        "family": "DL",
        "prediction": None,
        "metrics": {"mae": None, "rmse": None, "r2": None},
        "message": "Deep Learning not available or insufficient data.",
    }

    if not DL_AVAILABLE or np is None:
        return default_result

    if len(monthly_series) < MIN_MONTHS_FOR_DL:
        return default_result

    try:
        values = [max(float(item["total"]), 0.0) for item in monthly_series]
        scale = max(values) if max(values) > 0 else 1.0
        normalized_values = [value / scale for value in values]

        features = []
        targets = []
        for index in range(WINDOW_SIZE, len(normalized_values)):
            features.append(normalized_values[index - WINDOW_SIZE : index])
            targets.append(normalized_values[index])

        if len(features) < 4:
            return default_result

        feature_array = np.array(features, dtype="float32").reshape(-1, WINDOW_SIZE, 1)
        target_array = np.array(targets, dtype="float32")

        test_size = max(1, len(feature_array) // 3)
        train_size = len(feature_array) - test_size
        if train_size < 2:
            return default_result

        train_x = feature_array[:train_size]
        train_y = target_array[:train_size]
        test_x = feature_array[train_size:]
        test_y = target_array[train_size:]

        tf.keras.backend.clear_session()
        tf.random.set_seed(42)
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(WINDOW_SIZE, 1)),
                tf.keras.layers.LSTM(16),
                tf.keras.layers.Dense(8, activation="relu"),
                tf.keras.layers.Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse")
        callbacks = [tf.keras.callbacks.EarlyStopping(monitor="loss", patience=6, restore_best_weights=True)]
        model.fit(train_x, train_y, epochs=40, batch_size=min(4, len(train_x)), verbose=0, callbacks=callbacks)

        test_predictions = model.predict(test_x, verbose=0).flatten() * scale
        actual_values = (test_y * scale).tolist()
        predicted_values = [max(float(value), 0.0) for value in test_predictions.tolist()]
        metrics = calculate_metrics(actual_values, predicted_values)

        model.fit(feature_array, target_array, epochs=15, batch_size=min(4, len(feature_array)), verbose=0)
        next_input = np.array(normalized_values[-WINDOW_SIZE:], dtype="float32").reshape(1, WINDOW_SIZE, 1)
        next_prediction = max(float(model.predict(next_input, verbose=0).flatten()[0]) * scale, 0.0)

        return {
            "success": True,
            "name": "LSTM",
            "family": "DL",
            "prediction": round(next_prediction, 2),
            "metrics": metrics,
            "message": "LSTM forecast generated successfully.",
        }
    except Exception as exc:
        return {
            "success": False,
            "name": "LSTM",
            "family": "DL",
            "prediction": None,
            "metrics": {"mae": None, "rmse": None, "r2": None},
            "message": f"Deep Learning not available or insufficient data. Safe recovery: {exc}",
        }
