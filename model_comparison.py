from __future__ import annotations

import math
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

try:
    import tensorflow as tf

    TENSORFLOW_AVAILABLE = True
except Exception:
    tf = None
    TENSORFLOW_AVAILABLE = False


DATA_PATH = Path("data/data1.csv")
TRAIN_RATIO = 0.8
DEFAULT_LAG_COUNT = 3
INCOME_CATEGORIES = {"salary", "freelance", "bonus", "investment", "income"}


def configure_plot_style() -> None:
    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "black",
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "text.color": "black",
            "legend.facecolor": "white",
            "legend.edgecolor": "black",
            "legend.framealpha": 1.0,
            "axes.grid": False,
            "image.cmap": "gray",
        }
    )


def display_figure(figure: plt.Figure) -> None:
    plt.show()
    plt.close(figure)


def load_monthly_expenses(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    data_frame = pd.read_csv(csv_path)
    data_frame.columns = [str(column).strip().lower() for column in data_frame.columns]

    required_columns = {"date", "category", "amount"}
    if not required_columns.issubset(data_frame.columns):
        raise ValueError("Dataset must contain date, category, amount columns.")

    data_frame = data_frame[["date", "category", "amount"]].copy()
    data_frame["date"] = pd.to_datetime(data_frame["date"], errors="coerce")
    data_frame["category"] = data_frame["category"].astype(str).str.strip()
    data_frame["amount"] = pd.to_numeric(data_frame["amount"], errors="coerce")
    data_frame = data_frame.dropna(subset=["date", "category", "amount"])
    data_frame = data_frame.sort_values("date").reset_index(drop=True)

    expense_frame = data_frame[
        ~data_frame["category"].str.lower().isin(INCOME_CATEGORIES)
    ].copy()
    if expense_frame.empty:
        expense_frame = data_frame.copy()

    expense_frame["month"] = expense_frame["date"].dt.to_period("M").dt.to_timestamp()
    monthly_totals = (
        expense_frame.groupby("month", as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "monthly_total"})
        .sort_values("month")
        .reset_index(drop=True)
    )

    if len(monthly_totals) < 4:
        raise ValueError("At least 4 months of data are required.")

    return monthly_totals


def create_lag_features(monthly_totals: pd.DataFrame, lag_count: int) -> tuple[pd.DataFrame, list[str]]:
    adjusted_lag_count = min(lag_count, len(monthly_totals) - 2)
    if adjusted_lag_count < 1:
        raise ValueError("Not enough data to create lag features.")

    supervised = monthly_totals.copy()
    for lag in range(1, adjusted_lag_count + 1):
        supervised[f"lag_{lag}"] = supervised["monthly_total"].shift(lag)

    supervised = supervised.dropna().reset_index(drop=True)
    lag_columns = [f"lag_{lag}" for lag in range(1, adjusted_lag_count + 1)]
    return supervised, lag_columns


def split_time_series(
    supervised: pd.DataFrame, lag_columns: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], int]:
    features = supervised[lag_columns].to_numpy(dtype=float)
    target = supervised["monthly_total"].to_numpy(dtype=float)
    months = supervised["month"].dt.strftime("%Y-%m").tolist()

    split_index = int(len(supervised) * TRAIN_RATIO)
    split_index = max(1, min(split_index, len(supervised) - 1))

    x_train = features[:split_index]
    x_test = features[split_index:]
    y_train = target[:split_index]
    y_test = target[split_index:]
    test_months = months[split_index:]

    return x_train, x_test, y_train, y_test, test_months, split_index


def compute_regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    mae = mean_absolute_error(actual, predicted)
    rmse = math.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted) if len(actual) > 1 else None
    return {
        "mae": round(float(mae), 4),
        "rmse": round(float(rmse), 4),
        "r2": round(float(r2), 4) if r2 is not None else None,
    }


def compute_classification_metrics(
    actual: np.ndarray, predicted: np.ndarray, threshold: float
) -> dict[str, float | list[list[int]]]:
    actual_labels = (actual > threshold).astype(int)
    predicted_labels = (predicted > threshold).astype(int)
    matrix = confusion_matrix(actual_labels, predicted_labels, labels=[0, 1])

    return {
        "accuracy": round(float(accuracy_score(actual_labels, predicted_labels)), 4),
        "precision": round(float(precision_score(actual_labels, predicted_labels, zero_division=0)), 4),
        "recall": round(float(recall_score(actual_labels, predicted_labels, zero_division=0)), 4),
        "f1": round(float(f1_score(actual_labels, predicted_labels, zero_division=0)), 4),
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def build_skipped_result(model_name: str, reason: str) -> dict[str, object]:
    return {
        "model": model_name,
        "status": "skipped",
        "reason": reason,
        "actual": [],
        "predicted": [],
        "test_months": [],
        "mae": None,
        "rmse": None,
        "r2": None,
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1": None,
        "train_time": None,
        "prediction_time": None,
        "confusion_matrix": None,
    }


def plot_matrix(matrix_frame: pd.DataFrame, title: str) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix_frame.values, cmap="gray")
    axis.set_title(title)
    axis.set_xticks(range(len(matrix_frame.columns)))
    axis.set_yticks(range(len(matrix_frame.index)))
    axis.set_xticklabels(matrix_frame.columns, rotation=45, ha="right")
    axis.set_yticklabels(matrix_frame.index)

    for row_index in range(matrix_frame.shape[0]):
        for column_index in range(matrix_frame.shape[1]):
            axis.text(
                column_index,
                row_index,
                f"{matrix_frame.iloc[row_index, column_index]:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=9,
            )

    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    display_figure(figure)


def plot_confusion_matrix(model_name: str, matrix: list[list[int]]) -> None:
    matrix_array = np.array(matrix, dtype=int)

    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix_array, cmap="gray")
    axis.set_title(f"Confusion Matrix - {model_name}")
    axis.set_xlabel("Predicted Label")
    axis.set_ylabel("Actual Label")
    axis.set_xticks([0, 1])
    axis.set_yticks([0, 1])
    axis.set_xticklabels(["Low", "High"])
    axis.set_yticklabels(["Low", "High"])

    for row_index in range(matrix_array.shape[0]):
        for column_index in range(matrix_array.shape[1]):
            axis.text(
                column_index,
                row_index,
                str(matrix_array[row_index, column_index]),
                ha="center",
                va="center",
                color="black",
                fontsize=12,
                fontweight="bold",
            )

    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    display_figure(figure)


def plot_actual_vs_predicted(model_name: str, months: list[str], actual: list[float], predicted: list[float]) -> None:
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(months, actual, color="black", linestyle="-", marker="o", linewidth=2, label="Actual")
    axis.plot(months, predicted, color="black", linestyle="--", marker="s", linewidth=2, label="Predicted")
    axis.set_title(f"Actual vs Predicted - {model_name}")
    axis.set_xlabel("Month")
    axis.set_ylabel("Monthly Expense")
    axis.tick_params(axis="x", rotation=45)
    axis.legend()
    figure.tight_layout()
    display_figure(figure)


def plot_accuracy_comparison(results: list[dict[str, object]]) -> None:
    model_names = [str(result["model"]) for result in results]
    accuracy_values = [
        float(result["accuracy"]) if result["accuracy"] is not None else 0.0
        for result in results
    ]
    positions = np.arange(len(model_names))

    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(
        positions,
        accuracy_values,
        color="white",
        edgecolor="black",
        linewidth=1.5,
    )

    hatches = ["/", "\\", "x", "-"]
    for index, bar in enumerate(bars):
        bar.set_hatch(hatches[index % len(hatches)])
        label = "Skipped" if results[index]["status"] != "trained" else f"{accuracy_values[index]:.4f}"
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            label,
            ha="center",
            va="bottom",
            color="black",
        )

    axis.set_title("Accuracy Comparison")
    axis.set_xlabel("Model")
    axis.set_ylabel("Accuracy")
    axis.set_xticks(positions)
    axis.set_xticklabels(model_names, rotation=15, ha="right")
    axis.set_ylim(0, 1.05)
    figure.tight_layout()
    display_figure(figure)


def evaluate_model(
    model_name: str,
    model: object,
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    test_months: list[str],
    threshold: float,
) -> dict[str, object]:
    training_start = time.perf_counter()
    model.fit(x_train, y_train)
    training_time = time.perf_counter() - training_start

    prediction_start = time.perf_counter()
    predicted = np.maximum(model.predict(x_test), 0.0)
    prediction_time = time.perf_counter() - prediction_start

    regression_metrics = compute_regression_metrics(y_test, predicted)
    classification_metrics = compute_classification_metrics(y_test, predicted, threshold)

    return {
        "model": model_name,
        "status": "trained",
        "reason": None,
        "actual": y_test.tolist(),
        "predicted": predicted.tolist(),
        "test_months": test_months,
        "mae": regression_metrics["mae"],
        "rmse": regression_metrics["rmse"],
        "r2": regression_metrics["r2"],
        "accuracy": classification_metrics["accuracy"],
        "precision": classification_metrics["precision"],
        "recall": classification_metrics["recall"],
        "f1": classification_metrics["f1"],
        "train_time": round(float(training_time), 6),
        "prediction_time": round(float(prediction_time), 6),
        "confusion_matrix": classification_metrics["confusion_matrix"],
    }


def evaluate_lstm(
    monthly_totals: pd.DataFrame,
    lag_count: int,
    split_index: int,
    y_test: np.ndarray,
    test_months: list[str],
    threshold: float,
) -> dict[str, object]:
    if not TENSORFLOW_AVAILABLE or tf is None:
        return build_skipped_result("LSTM", "TensorFlow/Keras not available.")

    try:
        tf.keras.backend.clear_session()
        tf.random.set_seed(42)
        np.random.seed(42)

        series = monthly_totals["monthly_total"].to_numpy(dtype=np.float32)
        scaler_limit = split_index + lag_count
        scaler_source = series[:scaler_limit]
        series_min = float(np.min(scaler_source))
        series_max = float(np.max(scaler_source))
        scale = series_max - series_min if series_max != series_min else 1.0
        scaled_series = (series - series_min) / scale

        sequences = []
        targets = []
        for index in range(lag_count, len(scaled_series)):
            sequences.append(scaled_series[index - lag_count : index])
            targets.append(scaled_series[index])

        sequence_array = np.array(sequences, dtype=np.float32).reshape(-1, lag_count, 1)
        target_array = np.array(targets, dtype=np.float32)

        x_train = sequence_array[:split_index]
        x_test = sequence_array[split_index:]
        y_train = target_array[:split_index]

        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(lag_count, 1)),
                tf.keras.layers.LSTM(32),
                tf.keras.layers.Dense(16, activation="relu"),
                tf.keras.layers.Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse")

        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="loss",
            patience=15,
            restore_best_weights=True,
        )

        training_start = time.perf_counter()
        model.fit(
            x_train,
            y_train,
            epochs=200,
            batch_size=max(1, min(4, len(x_train))),
            verbose=0,
            callbacks=[early_stopping],
        )
        training_time = time.perf_counter() - training_start

        prediction_start = time.perf_counter()
        predicted_scaled = model.predict(x_test, verbose=0).reshape(-1)
        prediction_time = time.perf_counter() - prediction_start
        predicted = np.maximum((predicted_scaled * scale) + series_min, 0.0)

        regression_metrics = compute_regression_metrics(y_test, predicted)
        classification_metrics = compute_classification_metrics(y_test, predicted, threshold)

        return {
            "model": "LSTM",
            "status": "trained",
            "reason": None,
            "actual": y_test.tolist(),
            "predicted": predicted.tolist(),
            "test_months": test_months,
            "mae": regression_metrics["mae"],
            "rmse": regression_metrics["rmse"],
            "r2": regression_metrics["r2"],
            "accuracy": classification_metrics["accuracy"],
            "precision": classification_metrics["precision"],
            "recall": classification_metrics["recall"],
            "f1": classification_metrics["f1"],
            "train_time": round(float(training_time), 6),
            "prediction_time": round(float(prediction_time), 6),
            "confusion_matrix": classification_metrics["confusion_matrix"],
        }
    except Exception as error:
        return build_skipped_result("LSTM", f"LSTM skipped safely: {error}")


def build_comparison_table(results: list[dict[str, object]]) -> pd.DataFrame:
    rows = []
    for result in results:
        rows.append(
            {
                "Model": result["model"],
                "MAE": result["mae"],
                "RMSE": result["rmse"],
                "R2": result["r2"],
                "Accuracy": result["accuracy"],
                "Precision": result["precision"],
                "Recall": result["recall"],
                "F1": result["f1"],
                "Train Time": result["train_time"],
            }
        )
    return pd.DataFrame(rows)


def select_best_model(results: list[dict[str, object]]) -> str:
    trained_results = [result for result in results if result["status"] == "trained"]
    if not trained_results:
        return "No trained model available"

    def ranking_key(item: dict[str, object]) -> tuple[float, float, float]:
        accuracy_value = float(item["accuracy"]) if item["accuracy"] is not None else float("-inf")
        rmse_value = float(item["rmse"]) if item["rmse"] is not None else float("inf")
        r2_value = float(item["r2"]) if item["r2"] is not None else float("-inf")
        return (-accuracy_value, rmse_value, -r2_value)

    return str(min(trained_results, key=ranking_key)["model"])


def main() -> None:
    warnings.filterwarnings("ignore")
    np.random.seed(42)
    configure_plot_style()

    monthly_totals = load_monthly_expenses(DATA_PATH)
    supervised, lag_columns = create_lag_features(monthly_totals, DEFAULT_LAG_COUNT)
    x_train, x_test, y_train, y_test, test_months, split_index = split_time_series(
        supervised,
        lag_columns,
    )

    threshold = float(monthly_totals["monthly_total"].median())

    correlation_frame = supervised[lag_columns + ["monthly_total"]].corr()
    covariance_frame = supervised[lag_columns + ["monthly_total"]].cov()

    plot_matrix(correlation_frame, "Correlation Heatmap")
    plot_matrix(covariance_frame, "Covariance Matrix")

    results: list[dict[str, object]] = []

    sklearn_models = [
        ("Linear Regression", LinearRegression()),
        ("Random Forest Regressor", RandomForestRegressor(n_estimators=200, random_state=42)),
    ]

    for model_name, model in sklearn_models:
        result = evaluate_model(
            model_name=model_name,
            model=model,
            x_train=x_train,
            x_test=x_test,
            y_train=y_train,
            y_test=y_test,
            test_months=test_months,
            threshold=threshold,
        )
        results.append(result)

    lstm_result = evaluate_lstm(
        monthly_totals=monthly_totals,
        lag_count=len(lag_columns),
        split_index=split_index,
        y_test=y_test,
        test_months=test_months,
        threshold=threshold,
    )
    results.append(lstm_result)

    for result in results:
        if result["status"] != "trained":
            continue
        plot_actual_vs_predicted(
            model_name=str(result["model"]),
            months=[str(month) for month in result["test_months"]],
            actual=[float(value) for value in result["actual"]],
            predicted=[float(value) for value in result["predicted"]],
        )
        plot_confusion_matrix(
            model_name=str(result["model"]),
            matrix=[[int(value) for value in row] for row in result["confusion_matrix"]],
        )

    plot_accuracy_comparison(results)

    comparison_table = build_comparison_table(results)
    print(comparison_table.to_string(index=False))

    best_model = select_best_model(results)
    print(f"Best Model: {best_model}")


if __name__ == "__main__":
    main()
