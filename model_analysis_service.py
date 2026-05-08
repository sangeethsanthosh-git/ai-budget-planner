from __future__ import annotations

import base64
import math
import os
import re
import time
import warnings
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dateutil import parser as date_parser
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

try:
    import tensorflow as tf
except Exception:
    tf = None


TRAIN_RATIO = 0.8
LAG_DAYS = [1, 2, 3, 6, 12]
ROLLING_WINDOW = 3
LSTM_WINDOW = 7
LSTM_EPOCHS = 8
MIN_SUPERVISED_ROWS = 30
RANDOM_STATE = 42

INCOME_TERMS = {
    "income",
    "salary",
    "freelance",
    "bonus",
    "investment",
    "others",
}

CATEGORY_ALIASES = {
    "food": "Food",
    "foods": "Food",
    "fod": "Food",
    "rent": "Rent",
    "rentt": "Rent",
    "transport": "Transport",
    "travel": "Travel",
    "utilities": "Utilities",
    "utility": "Utilities",
    "utilties": "Utilities",
    "utlities": "Utilities",
    "entertainment": "Entertainment",
    "entertainmnt": "Entertainment",
    "healthcare": "Healthcare",
    "health": "Healthcare",
    "education": "Education",
    "educaton": "Education",
    "shopping": "Shopping",
    "bills": "Bills",
    "bill": "Bills",
    "other": "Other",
    "others": "Other",
}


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
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
        }
    )


def normalize_column_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def normalize_category_value(value: Any) -> str:
    if value is None:
        return "Other"

    cleaned = re.sub(r"[^a-z]", "", str(value).strip().lower())
    if not cleaned:
        return "Other"
    if cleaned in CATEGORY_ALIASES:
        return CATEGORY_ALIASES[cleaned]
    if cleaned.startswith("food"):
        return "Food"
    if cleaned.startswith("rent"):
        return "Rent"
    if cleaned.startswith("trans"):
        return "Transport"
    if cleaned.startswith("util"):
        return "Utilities"
    if cleaned.startswith("entertain"):
        return "Entertainment"
    if cleaned.startswith("educ"):
        return "Education"
    if cleaned.startswith("health"):
        return "Healthcare"
    if cleaned.startswith("shop"):
        return "Shopping"
    if cleaned.startswith("travel"):
        return "Travel"
    if cleaned.startswith("bill"):
        return "Bills"
    if cleaned in INCOME_TERMS:
        return cleaned.title()
    return "Other"


def parse_single_date(value: Any) -> pd.Timestamp:
    if pd.isna(value):
        return pd.NaT

    text = str(value).strip()
    if not text or text.lower() in {"nan", "nat", "none", "null", "n/a"}:
        return pd.NaT

    try:
        return pd.to_datetime(text, format="mixed", errors="raise")
    except Exception:
        pass

    for dayfirst in (False, True):
        try:
            return pd.Timestamp(date_parser.parse(text, dayfirst=dayfirst, fuzzy=False))
        except Exception:
            continue
    return pd.NaT


def parse_mixed_dates(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.replace(
        {
            "": np.nan,
            "nan": np.nan,
            "NaN": np.nan,
            "None": np.nan,
            "none": np.nan,
            "null": np.nan,
            "N/A": np.nan,
            "n/a": np.nan,
        }
    )

    try:
        parsed = pd.to_datetime(cleaned, errors="coerce", format="mixed")
    except Exception:
        parsed = pd.to_datetime(cleaned, errors="coerce")

    unresolved_mask = parsed.isna() & cleaned.notna()
    if unresolved_mask.any():
        parsed.loc[unresolved_mask] = cleaned.loc[unresolved_mask].apply(parse_single_date)
    return pd.to_datetime(parsed, errors="coerce")


def parse_amounts(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.str.replace("ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¹", "", regex=False)
    cleaned = cleaned.str.replace("Ã¢â€šÂ¹", "", regex=False)
    cleaned = cleaned.str.replace(r"(?i)\brs\.?\b", "", regex=True)
    cleaned = cleaned.str.replace(",", "", regex=False)
    cleaned = cleaned.str.replace(r"[^\d\.\-]", "", regex=True)
    cleaned = cleaned.replace({"": np.nan, "-": np.nan, ".": np.nan, "-.": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def build_skipped_result(model_name: str, reason: str) -> dict[str, Any]:
    return {
        "model": model_name,
        "status": "skipped",
        "reason": reason,
        "actual": [],
        "predicted": [],
        "test_dates": [],
        "mae": None,
        "rmse": None,
        "mape": None,
        "nrmse": None,
        "r2": None,
        "train_time": None,
        "prediction_time": None,
        "forecast_value": None,
        "trained_model": None,
    }


class BudgetModelService:
    def __init__(self, base_dir: str | Path) -> None:
        configure_plot_style()
        self.base_dir = Path(base_dir)
        self.tensorflow_available = tf is not None
        self.sklearn_available = True
        self.startup_messages: list[str] = []
        self.dataset_paths: list[Path] = []
        self.dataset_frame = pd.DataFrame(columns=["date", "amount", "category", "source"])
        self.base_analysis_core = self._build_empty_analysis(["No expense data available for analysis yet."])

    def load_startup_data(self) -> None:
        self.startup_messages = []
        self.dataset_frame = pd.DataFrame(columns=["date", "amount", "category", "source"])
        self.base_analysis_core = self._build_empty_analysis(["No expense data available for analysis yet."])

    def invalidate_user_cache(self, _user_id: int) -> None:
        return None

    def invalidate_all_caches(self) -> None:
        return None

    def get_base_analysis(self, include_charts: bool = False, render_mode: str = "buffer") -> dict[str, Any]:
        return self._serialize_analysis(self.base_analysis_core, include_charts=include_charts, render_mode=render_mode)

    def get_user_analysis(
        self,
        user_id: int,
        user_records: list[dict[str, Any]],
        include_charts: bool = False,
        render_mode: str = "buffer",
    ) -> dict[str, Any]:
        if not user_records:
            analysis = self._build_empty_analysis(["No expense data available for analysis yet."])
            return self._serialize_analysis(analysis, include_charts=include_charts, render_mode=render_mode)

        combined_frame = self._build_combined_frame(user_records)
        analysis = self._build_analysis_core(combined_frame, [f"Daily expense data ready for user {user_id}."])
        return self._serialize_analysis(analysis, include_charts=include_charts, render_mode=render_mode)

    def run_standalone_analysis(self) -> dict[str, Any]:
        analysis = self.get_base_analysis(include_charts=True, render_mode="show")
        print(pd.DataFrame(analysis["comparison_rows"]).fillna("Skipped").to_string(index=False))
        print(f"Best Model: {analysis['best_model_name']}")
        return analysis

    def _build_combined_frame(self, user_records: list[dict[str, Any]]) -> pd.DataFrame:
        user_frame = self._convert_user_records_to_frame(user_records)
        if user_frame.empty:
            return pd.DataFrame(columns=["date", "amount", "category", "source"])
        return user_frame.sort_values("date").reset_index(drop=True)

    def _convert_user_records_to_frame(self, user_records: list[dict[str, Any]]) -> pd.DataFrame:
        frame = pd.DataFrame(user_records)
        if frame.empty:
            return pd.DataFrame(columns=["date", "amount", "category", "source"])

        if "entry_type" in frame.columns:
            frame = frame[frame["entry_type"].astype(str).str.lower() == "expense"].copy()
        elif "category" in frame.columns:
            frame = frame[~frame["category"].astype(str).str.lower().isin(INCOME_TERMS)].copy()

        if frame.empty or "date" not in frame.columns or "amount" not in frame.columns:
            return pd.DataFrame(columns=["date", "amount", "category", "source"])

        frame["date"] = parse_mixed_dates(frame["date"]).dt.normalize()
        frame["amount"] = parse_amounts(frame["amount"])
        if "category" in frame.columns:
            frame["category"] = frame["category"].apply(normalize_category_value)
        else:
            frame["category"] = "Other"

        frame = frame.dropna(subset=["date", "amount"])
        frame = frame[frame["amount"] > 0].copy()
        frame["source"] = "user"
        return frame[["date", "amount", "category", "source"]]

    def _build_empty_analysis(self, messages: list[str]) -> dict[str, Any]:
        return {
            "messages": list(messages),
            "monthly_series": [],
            "daily_series": [],
            "feature_frame": pd.DataFrame(),
            "results": [],
            "deep_learning_result": build_skipped_result("LSTM", "TensorFlow/Keras is unavailable."),
            "comparison_rows": [],
            "best_model_name": "Unavailable",
            "best_model": {
                "name": "Unavailable",
                "mape": None,
                "nrmse": None,
                "mae": None,
                "rmse": None,
                "r2": None,
                "forecast_value": None,
            },
            "forecast_result": {
                "success": False,
                "prediction": None,
                "model_name": "Unavailable",
                "mape": None,
                "nrmse": None,
                "r2": None,
                "target_period": "next day",
            },
            "record_count": 0,
            "daily_point_count": 0,
            "monthly_point_count": 0,
            "trained_models": {},
            "threshold": None,
        }

    def _build_analysis_core(self, combined_frame: pd.DataFrame, seed_messages: list[str] | None = None) -> dict[str, Any]:
        messages = list(seed_messages or [])
        if combined_frame.empty:
            messages.append("No cleaned daily expense records available for analysis.")
            return self._build_empty_analysis(messages)

        daily_totals = self._build_daily_totals(combined_frame)
        supervised, feature_columns = self._create_daily_features(daily_totals)

        if len(supervised) < MIN_SUPERVISED_ROWS:
            messages.append("Not enough daily data after feature engineering to train forecasting models.")
            analysis = self._build_empty_analysis(messages)
            analysis["daily_series"] = self._daily_series_to_records(daily_totals)
            analysis["forecast_result"] = self._build_fallback_forecast(daily_totals)
            analysis["record_count"] = int(len(combined_frame))
            analysis["daily_point_count"] = int(len(daily_totals))
            return analysis

        split_index = self._compute_split_index(len(supervised))
        x_train, x_test, y_train, y_test, test_dates = self._split_time_series(supervised, feature_columns)
        full_x = supervised[feature_columns].to_numpy(dtype=float)
        full_y = supervised["daily_total"].to_numpy(dtype=float)

        models = [
            ("Linear Regression", LinearRegression()),
            (
                "Ridge Regression",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("ridge", Ridge(alpha=1.0)),
                    ]
                ),
            ),
            (
                "Random Forest",
                RandomForestRegressor(
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]

        results: list[dict[str, Any]] = []
        trained_models: dict[str, Any] = {}
        for model_name, model in models:
            result = self._evaluate_model(
                model_name=model_name,
                model=model,
                x_train=x_train,
                x_test=x_test,
                y_train=y_train,
                y_test=y_test,
                full_x=full_x,
                full_y=full_y,
                test_dates=test_dates,
                daily_totals=daily_totals,
                feature_columns=feature_columns,
            )
            results.append(result)
            if result["status"] == "trained":
                trained_models[model_name] = result["trained_model"]

        lstm_result = self._evaluate_lstm_model(daily_totals, split_index)
        results.append(lstm_result)
        if lstm_result["status"] == "trained":
            trained_models["LSTM"] = lstm_result["trained_model"]

        comparison_rows = self._build_comparison_rows(results)
        best_model_name, best_result = self._select_best_model(results)

        if best_result is None:
            forecast_result = self._build_fallback_forecast(daily_totals)
            best_model = self._build_empty_analysis([])["best_model"]
        else:
            best_model = {
                "name": best_model_name,
                "mape": best_result["mape"],
                "nrmse": best_result["nrmse"],
                "mae": best_result["mae"],
                "rmse": best_result["rmse"],
                "r2": best_result["r2"],
                "forecast_value": best_result["forecast_value"],
            }
            forecast_result = {
                "success": True,
                "prediction": best_result["forecast_value"],
                "model_name": best_model_name,
                "mape": best_result["mape"],
                "nrmse": best_result["nrmse"],
                "r2": best_result["r2"],
                "target_period": "next day",
            }

        return {
            "messages": messages,
            "monthly_series": [],
            "daily_series": self._daily_series_to_records(daily_totals),
            "feature_frame": supervised[feature_columns + ["daily_total"]].copy(),
            "results": results,
            "deep_learning_result": dict(lstm_result),
            "comparison_rows": comparison_rows,
            "best_model_name": best_model_name,
            "best_model": best_model,
            "forecast_result": forecast_result,
            "record_count": int(len(combined_frame)),
            "daily_point_count": int(len(daily_totals)),
            "monthly_point_count": 0,
            "trained_models": trained_models,
            "threshold": None,
        }

    def _build_daily_totals(self, frame: pd.DataFrame) -> pd.DataFrame:
        daily = (
            frame.assign(date=pd.to_datetime(frame["date"]).dt.normalize())
            .groupby("date", as_index=False)["amount"]
            .sum()
            .rename(columns={"amount": "daily_total"})
            .sort_values("date")
        )
        daily["daily_total"] = daily["daily_total"].astype(float)
        return daily

    def _create_daily_features(self, daily_totals: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        supervised = daily_totals.copy()

        for lag in LAG_DAYS:
            supervised[f"lag_{lag}"] = supervised["daily_total"].shift(lag)

        supervised["rolling_mean_3"] = supervised["daily_total"].shift(1).rolling(ROLLING_WINDOW).mean()
        supervised["trend"] = np.arange(len(supervised), dtype=float)

        feature_columns = [f"lag_{lag}" for lag in LAG_DAYS] + ["rolling_mean_3", "trend"]
        supervised = supervised.dropna(subset=feature_columns + ["daily_total"]).reset_index(drop=True)
        return supervised, feature_columns

    def _compute_split_index(self, row_count: int) -> int:
        return max(1, min(int(row_count * TRAIN_RATIO), row_count - 1))

    def _split_time_series(
        self,
        supervised: pd.DataFrame,
        feature_columns: list[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
        split_index = self._compute_split_index(len(supervised))
        train_frame = supervised.iloc[:split_index]
        test_frame = supervised.iloc[split_index:]

        x_train = train_frame[feature_columns].to_numpy(dtype=float)
        x_test = test_frame[feature_columns].to_numpy(dtype=float)
        y_train = train_frame["daily_total"].to_numpy(dtype=float)
        y_test = test_frame["daily_total"].to_numpy(dtype=float)
        test_dates = [pd.Timestamp(value).strftime("%Y-%m-%d") for value in test_frame["date"]]
        return x_train, x_test, y_train, y_test, test_dates

    def _evaluate_model(
        self,
        model_name: str,
        model: Any,
        x_train: np.ndarray,
        x_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        full_x: np.ndarray,
        full_y: np.ndarray,
        test_dates: list[str],
        daily_totals: pd.DataFrame,
        feature_columns: list[str],
    ) -> dict[str, Any]:
        training_start = time.perf_counter()
        model.fit(x_train, y_train)
        training_time = time.perf_counter() - training_start

        prediction_start = time.perf_counter()
        predicted = np.maximum(model.predict(x_test), 0.0)
        prediction_time = time.perf_counter() - prediction_start

        final_model = clone(model)
        final_model.fit(full_x, full_y)
        next_features = self._build_next_feature_vector(daily_totals, feature_columns)
        forecast_value = float(np.maximum(final_model.predict(next_features), 0.0)[0])
        metrics = self._compute_regression_metrics(y_test, predicted)

        return {
            "model": model_name,
            "status": "trained",
            "reason": None,
            "actual": y_test.tolist(),
            "predicted": predicted.tolist(),
            "test_dates": test_dates,
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "mape": metrics["mape"],
            "nrmse": metrics["nrmse"],
            "r2": metrics["r2"],
            "train_time": round(float(training_time), 6),
            "prediction_time": round(float(prediction_time), 6),
            "forecast_value": round(forecast_value, 2),
            "trained_model": final_model,
        }

    def _evaluate_lstm_model(self, daily_totals: pd.DataFrame, split_index: int) -> dict[str, Any]:
        if tf is None:
            return build_skipped_result("LSTM", "TensorFlow/Keras is unavailable.")

        if len(daily_totals) <= LSTM_WINDOW + 5:
            return build_skipped_result("LSTM", "Not enough daily rows for LSTM sequence training.")

        try:
            tf.keras.backend.clear_session()
            tf.random.set_seed(RANDOM_STATE)
            np.random.seed(RANDOM_STATE)

            values = daily_totals["daily_total"].to_numpy(dtype=np.float32).reshape(-1, 1)
            scaler = MinMaxScaler()
            scaler.fit(values[:split_index])
            scaled_values = scaler.transform(values).reshape(-1)

            sequences, targets, sequence_dates = self._build_lstm_sequences(
                scaled_values,
                daily_totals["date"],
                LSTM_WINDOW,
            )
            sequence_split = max(1, min(split_index - LSTM_WINDOW, len(sequences) - 1))
            x_train = sequences[:sequence_split]
            x_test = sequences[sequence_split:]
            y_train = targets[:sequence_split]
            y_test = targets[sequence_split:]
            test_dates = [pd.Timestamp(value).strftime("%Y-%m-%d") for value in sequence_dates[sequence_split:]]

            if len(x_train) == 0 or len(x_test) == 0:
                return build_skipped_result("LSTM", "Not enough post-window rows for LSTM train-test split.")

            model = tf.keras.Sequential(
                [
                    tf.keras.layers.Input(shape=(LSTM_WINDOW, 1)),
                    tf.keras.layers.LSTM(32),
                    tf.keras.layers.Dense(1),
                ]
            )
            model.compile(optimizer="adam", loss="mse")

            training_start = time.perf_counter()
            model.fit(
                x_train,
                y_train,
                epochs=LSTM_EPOCHS,
                batch_size=min(16, max(1, len(x_train))),
                verbose=0,
            )
            training_time = time.perf_counter() - training_start

            prediction_start = time.perf_counter()
            predicted_scaled = model.predict(x_test, verbose=0).reshape(-1, 1)
            predicted = scaler.inverse_transform(predicted_scaled).reshape(-1)
            predicted = np.maximum(predicted, 0.0)
            prediction_time = time.perf_counter() - prediction_start

            full_model = tf.keras.models.clone_model(model)
            full_model.compile(optimizer="adam", loss="mse")
            full_model.fit(
                sequences,
                targets,
                epochs=LSTM_EPOCHS,
                batch_size=min(16, max(1, len(sequences))),
                verbose=0,
            )

            next_window = scaled_values[-LSTM_WINDOW:].reshape(1, LSTM_WINDOW, 1)
            next_prediction_scaled = full_model.predict(next_window, verbose=0).reshape(-1, 1)
            forecast_value = float(np.maximum(scaler.inverse_transform(next_prediction_scaled).reshape(-1)[0], 0.0))
            actual = scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(-1)
            metrics = self._compute_regression_metrics(actual.astype(float), predicted.astype(float))

            return {
                "model": "LSTM",
                "status": "trained",
                "reason": None,
                "actual": actual.astype(float).tolist(),
                "predicted": predicted.astype(float).tolist(),
                "test_dates": test_dates,
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "mape": metrics["mape"],
                "nrmse": metrics["nrmse"],
                "r2": metrics["r2"],
                "train_time": round(float(training_time), 6),
                "prediction_time": round(float(prediction_time), 6),
                "forecast_value": round(forecast_value, 2),
                "trained_model": full_model,
            }
        except Exception as error:
            return build_skipped_result("LSTM", f"LSTM skipped safely: {error}")

    def _build_lstm_sequences(
        self,
        values: np.ndarray,
        dates: pd.Series,
        window_size: int,
    ) -> tuple[np.ndarray, np.ndarray, list[pd.Timestamp]]:
        sequences: list[np.ndarray] = []
        targets: list[float] = []
        target_dates: list[pd.Timestamp] = []

        for index in range(window_size, len(values)):
            sequences.append(values[index - window_size : index].reshape(window_size, 1))
            targets.append(float(values[index]))
            target_dates.append(pd.Timestamp(dates.iloc[index]))

        return np.array(sequences, dtype=np.float32), np.array(targets, dtype=np.float32), target_dates

    def _build_next_feature_vector(self, daily_totals: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
        values = daily_totals["daily_total"].astype(float).to_numpy()
        feature_values: dict[str, float] = {}

        for lag in LAG_DAYS:
            feature_values[f"lag_{lag}"] = float(values[-lag]) if len(values) >= lag else 0.0

        feature_values["rolling_mean_3"] = (
            float(np.mean(values[-ROLLING_WINDOW:])) if len(values) >= ROLLING_WINDOW else float(np.mean(values))
        )
        feature_values["trend"] = float(len(values))
        return np.array([[feature_values[column] for column in feature_columns]], dtype=float)

    def _compute_regression_metrics(self, actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
        mae = mean_absolute_error(actual, predicted)
        rmse = math.sqrt(mean_squared_error(actual, predicted))
        r2 = r2_score(actual, predicted) if len(actual) > 1 else None

        non_zero_mask = np.abs(actual) > 1e-8
        mape = (
            float(np.mean(np.abs((actual[non_zero_mask] - predicted[non_zero_mask]) / actual[non_zero_mask])) * 100)
            if np.any(non_zero_mask)
            else None
        )

        mean_actual = float(np.mean(actual))
        nrmse = float(rmse / mean_actual) if abs(mean_actual) > 1e-8 else None
        return {
            "mae": round(float(mae), 4),
            "rmse": round(float(rmse), 4),
            "mape": round(float(mape), 4) if mape is not None else None,
            "nrmse": round(float(nrmse), 4) if nrmse is not None else None,
            "r2": round(float(r2), 4) if r2 is not None else None,
        }

    def _build_fallback_forecast(self, daily_totals: pd.DataFrame) -> dict[str, Any]:
        if daily_totals.empty:
            prediction = None
        else:
            recent_values = daily_totals["daily_total"].tail(ROLLING_WINDOW).astype(float)
            prediction = round(float(recent_values.mean()), 2)

        return {
            "success": prediction is not None,
            "prediction": prediction,
            "model_name": "Recent Daily Average",
            "mape": None,
            "nrmse": None,
            "r2": None,
            "target_period": "next day",
        }

    def _build_comparison_rows(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for result in results:
            rows.append(
                {
                    "Model": result["model"],
                    "MAE": result["mae"],
                    "RMSE": result["rmse"],
                    "MAPE": result["mape"],
                    "NRMSE": result["nrmse"],
                    "R2": result["r2"],
                    "Train Time": result["train_time"],
                }
            )
        return rows

    def _select_best_model(self, results: list[dict[str, Any]]) -> tuple[str, dict[str, Any] | None]:
        trained_results = [result for result in results if result["status"] == "trained" and result["nrmse"] is not None]
        if not trained_results:
            return "Unavailable", None

        def ranking_key(item: dict[str, Any]) -> tuple[float, float]:
            nrmse_value = float(item["nrmse"]) if item["nrmse"] is not None else float("inf")
            r2_value = float(item["r2"]) if item["r2"] is not None else float("-inf")
            return (nrmse_value, -r2_value)

        best = min(trained_results, key=ranking_key)
        return str(best["model"]), best

    def _daily_series_to_records(self, daily_totals: pd.DataFrame) -> list[dict[str, Any]]:
        return [
            {
                "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
                "label": pd.Timestamp(row["date"]).strftime("%d %b %Y"),
                "total": round(float(row["daily_total"]), 2),
            }
            for _, row in daily_totals.iterrows()
        ]

    def _serialize_analysis(self, analysis_core: dict[str, Any], include_charts: bool, render_mode: str) -> dict[str, Any]:
        payload = {
            "messages": list(analysis_core.get("messages", [])),
            "monthly_series": list(analysis_core.get("monthly_series", [])),
            "daily_series": list(analysis_core.get("daily_series", [])),
            "deep_learning_result": dict(
                analysis_core.get("deep_learning_result", build_skipped_result("LSTM", "Unavailable."))
            ),
            "comparison_rows": [dict(row) for row in analysis_core.get("comparison_rows", [])],
            "best_model_name": analysis_core.get("best_model_name", "Unavailable"),
            "best_model": dict(analysis_core.get("best_model", {})),
            "forecast_result": dict(analysis_core.get("forecast_result", {})),
            "record_count": int(analysis_core.get("record_count", 0)),
            "daily_point_count": int(analysis_core.get("daily_point_count", 0)),
            "monthly_point_count": int(analysis_core.get("monthly_point_count", 0)),
            "threshold": analysis_core.get("threshold"),
        }
        payload["charts"] = self._build_chart_payload(analysis_core, render_mode) if include_charts else {}
        return payload

    def _build_chart_payload(self, analysis_core: dict[str, Any], render_mode: str) -> dict[str, Any]:
        feature_frame = analysis_core.get("feature_frame")
        results = analysis_core.get("results", [])
        best_model_name = str(analysis_core.get("best_model_name", "Unavailable"))
        charts: dict[str, Any] = {"model_charts": []}

        if isinstance(feature_frame, pd.DataFrame) and not feature_frame.empty:
            charts["correlation_heatmap"] = self._render_heatmap(
                feature_frame.corr(numeric_only=True),
                "Daily Feature Correlation",
                render_mode,
            )
            charts["covariance_heatmap"] = self._render_heatmap(
                feature_frame.cov(numeric_only=True),
                "Daily Feature Covariance",
                render_mode,
            )
        else:
            charts["correlation_heatmap"] = None
            charts["covariance_heatmap"] = None

        charts["nrmse_comparison"] = self._render_nrmse_comparison(results, best_model_name, render_mode)

        for result in results:
            charts["model_charts"].append(
                {
                    "model": result["model"],
                    "status": result["status"],
                    "reason": result["reason"],
                    "actual_vs_predicted": self._render_actual_vs_predicted(result, render_mode)
                    if result["status"] == "trained"
                    else None,
                }
            )
        return charts

    def _render_heatmap(self, matrix_frame: pd.DataFrame, title: str, render_mode: str) -> str | None:
        if matrix_frame.empty:
            return None

        figure, axis = plt.subplots(figsize=(8, 6))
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
                    fontsize=8,
                )

        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        figure.tight_layout()
        return self._finalize_figure(figure, render_mode)

    def _render_actual_vs_predicted(self, result: dict[str, Any], render_mode: str) -> str | None:
        figure, axis = plt.subplots(figsize=(10, 5))
        axis.plot(result["test_dates"], result["actual"], color="black", linewidth=2, label="Actual")
        axis.plot(result["test_dates"], result["predicted"], color="#7f7f7f", linestyle="--", linewidth=2, label="Predicted")
        axis.set_title(f"Actual vs Predicted - {result['model']}")
        axis.set_xlabel("Date")
        axis.set_ylabel("Daily Expense")
        tick_step = max(1, len(result["test_dates"]) // 8)
        axis.set_xticks(result["test_dates"][::tick_step])
        axis.tick_params(axis="x", rotation=45)
        axis.legend()
        figure.tight_layout()
        return self._finalize_figure(figure, render_mode)

    def _render_nrmse_comparison(
        self,
        results: list[dict[str, Any]],
        best_model_name: str,
        render_mode: str,
    ) -> str | None:
        if not results:
            return None

        model_names = [str(result["model"]) for result in results]
        nrmse_values = [float(result["nrmse"]) if result["nrmse"] is not None else 0.0 for result in results]
        positions = np.arange(len(model_names))
        bar_colors = ["#111111" if name == best_model_name else "#d3d3d3" for name in model_names]

        figure, axis = plt.subplots(figsize=(8, 5))
        bars = axis.bar(positions, nrmse_values, color=bar_colors, edgecolor="black", linewidth=1.2)

        for index, bar in enumerate(bars):
            label = "Skipped" if results[index]["status"] != "trained" else f"{nrmse_values[index]:.4f}"
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                label,
                ha="center",
                va="bottom",
                color="black",
            )

        axis.set_title("Model Performance Comparison (NRMSE)")
        axis.set_xlabel("Model")
        axis.set_ylabel("NRMSE")
        axis.set_xticks(positions)
        axis.set_xticklabels(model_names, rotation=15, ha="right")
        axis.set_ylim(0, max(max(nrmse_values) * 1.2, 0.05))
        figure.tight_layout()
        return self._finalize_figure(figure, render_mode)

    def _finalize_figure(self, figure: plt.Figure, render_mode: str) -> str | None:
        if render_mode == "show":
            plt.show()
            plt.close(figure)
            return None

        buffer = BytesIO()
        figure.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
        plt.close(figure)
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    service = BudgetModelService(Path(__file__).resolve().parent)
    service.run_standalone_analysis()
