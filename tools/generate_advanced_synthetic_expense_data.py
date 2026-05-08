from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_SEED = 42
OUTPUT_PATH = Path("data/advanced_synthetic_expense_data.csv")
CATEGORIES = ["Food", "Rent", "Travel", "Shopping", "Utilities", "Health", "Entertainment"]
PAYMENT_MODES = ["Cash", "UPI", "Card"]


def seasonal_multiplier(date: pd.Timestamp) -> float:
    multiplier = 1.0
    if date.month == 12:
        multiplier += 0.30
    if date.month in {4, 5}:
        multiplier += 0.20
    if date.month in {8, 9}:
        multiplier += 0.25
    return multiplier


def salary_cycle_multiplier(date: pd.Timestamp) -> float:
    if date.day <= 10:
        return 1.18
    if date.day >= 24:
        return 0.88
    return 1.0


def weekly_multiplier(date: pd.Timestamp) -> float:
    return 1.30 if date.weekday() >= 5 else 1.0


def dominant_category(date: pd.Timestamp, has_outlier: bool, rng: np.random.Generator) -> str:
    if date.day == 3:
        return "Rent"
    if date.day == 15:
        return "Utilities"
    if has_outlier:
        return str(rng.choice(["Health", "Shopping", "Travel"], p=[0.40, 0.35, 0.25]))
    if date.month in {4, 5} and rng.random() < 0.24:
        return "Travel"
    if date.month in {8, 9, 12} and rng.random() < 0.28:
        return str(rng.choice(["Shopping", "Entertainment"], p=[0.60, 0.40]))
    if date.weekday() >= 5:
        return str(rng.choice(["Food", "Entertainment", "Shopping"], p=[0.45, 0.35, 0.20]))
    return str(rng.choice(["Food", "Shopping", "Utilities", "Health", "Entertainment"], p=[0.52, 0.17, 0.11, 0.08, 0.12]))


def payment_mode_for(category: str, rng: np.random.Generator) -> str:
    if category == "Rent":
        return str(rng.choice(PAYMENT_MODES, p=[0.03, 0.77, 0.20]))
    if category in {"Shopping", "Travel", "Health"}:
        return str(rng.choice(PAYMENT_MODES, p=[0.10, 0.35, 0.55]))
    return str(rng.choice(PAYMENT_MODES, p=[0.28, 0.52, 0.20]))


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    enriched["month"] = enriched["date"].dt.month
    enriched["year"] = enriched["date"].dt.year
    enriched["day_of_month"] = enriched["date"].dt.day
    enriched["day_of_week"] = enriched["date"].dt.dayofweek
    enriched["trend"] = np.arange(len(enriched), dtype=int)

    for lag in (2, 3, 6, 12):
        enriched[f"lag_{lag}"] = enriched["amount"].shift(lag)

    enriched["rolling_mean_7"] = enriched["amount"].shift(1).rolling(7).mean()

    # Backfill the first few rows so the final ML-ready CSV has no missing values.
    feature_columns = ["lag_2", "lag_3", "lag_6", "lag_12", "rolling_mean_7"]
    enriched[feature_columns] = enriched[feature_columns].bfill().ffill()
    return enriched


def generate_dataset(
    noise_scale: float,
    outlier_rate: float,
    low_spend_rate: float,
    seasonal_jitter_scale: float,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", "2024-12-31", freq="D")
    records: list[dict[str, object]] = []
    month_jitter = {
        month_start: rng.normal(1.0, seasonal_jitter_scale)
        for month_start in pd.date_range(dates.min(), dates.max(), freq="MS")
    }

    previous_amount = 1450.0
    for index, date in enumerate(dates):
        years_elapsed = index / 365.25
        inflation = 1.0 + (0.065 * years_elapsed)
        base = 1250.0 * inflation
        current_month = date.replace(day=1)
        has_outlier = rng.random() < outlier_rate
        has_low_spend_day = rng.random() < low_spend_rate and date.day not in {3, 15}
        category = dominant_category(date, has_outlier, rng)
        category_multipliers = {
            "Food": 0.95,
            "Rent": 1.00,
            "Travel": 1.35,
            "Shopping": 1.22,
            "Utilities": 0.90,
            "Health": 1.15,
            "Entertainment": 1.05,
        }
        category_variability = rng.normal(category_multipliers[category], 0.08)
        structured_signal = (
            base
            * seasonal_multiplier(date)
            * salary_cycle_multiplier(date)
            * weekly_multiplier(date)
            * float(month_jitter[current_month])
            * category_variability
        )

        if date.day == 3:
            structured_signal += rng.normal(17500 * inflation, 900)
        if date.day == 15:
            structured_signal += rng.normal(2600 * inflation, 300)

        # Keep some temporal continuity, but do not let yesterday's value dominate.
        expected_amount = (0.88 * structured_signal) + (0.12 * previous_amount)
        noise = rng.normal(0, noise_scale * expected_amount)
        amount = expected_amount + noise

        if has_outlier and date.day not in {3, 15}:
            amount += rng.uniform(4500, 12500) * inflation
        if has_low_spend_day:
            amount *= rng.uniform(0.40, 0.70)

        amount = float(np.clip(amount, 450, 36000))
        records.append(
            {
                "date": date,
                "amount": round(amount, 2),
                "category": category,
                "payment_mode": payment_mode_for(category, rng),
            }
        )
        previous_amount = amount

    frame = pd.DataFrame(records)
    frame = add_features(frame)
    frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")
    return frame[
        [
            "date",
            "amount",
            "category",
            "payment_mode",
            "month",
            "year",
            "day_of_week",
            "day_of_month",
            "trend",
            "lag_2",
            "lag_3",
            "lag_6",
            "lag_12",
            "rolling_mean_7",
        ]
    ]


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    predicted = np.maximum(predicted, 0.0)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(math.sqrt(mean_squared_error(actual, predicted))),
        "mape": float(np.mean(np.abs((actual - predicted) / actual)) * 100),
        "r2": float(r2_score(actual, predicted)),
    }


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )


def evaluate_dataset(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    model_frame = frame.copy()
    feature_columns = [
        "month",
        "year",
        "day_of_week",
        "day_of_month",
        "trend",
        "category",
        "payment_mode",
        "lag_2",
        "lag_3",
        "lag_6",
        "lag_12",
        "rolling_mean_7",
    ]
    x = model_frame[feature_columns]
    y = model_frame["amount"]
    numeric_features = [
        "month",
        "year",
        "day_of_week",
        "day_of_month",
        "trend",
        "lag_2",
        "lag_3",
        "lag_6",
        "lag_12",
        "rolling_mean_7",
    ]
    categorical_features = ["category", "payment_mode"]
    train_mask = pd.to_datetime(model_frame["date"]).dt.year <= 2023
    test_mask = pd.to_datetime(model_frame["date"]).dt.year == 2024

    x_train = x.loc[train_mask]
    y_train = y.loc[train_mask]
    x_test = x.loc[test_mask]
    y_test = y.loc[test_mask].to_numpy(dtype=float)

    models = {
        "Naive Previous Value": None,
        "Ridge Regression": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=250,
                        max_depth=8,
                        min_samples_leaf=3,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
    }

    results: dict[str, dict[str, float]] = {}
    naive_predictions = model_frame.loc[test_mask, "amount"].shift(1)
    first_test_index = model_frame.index[test_mask][0]
    naive_predictions.iloc[0] = model_frame.loc[first_test_index - 1, "amount"]
    results["Naive Previous Value"] = compute_metrics(y_test, naive_predictions.to_numpy(dtype=float))

    for model_name, model in models.items():
        if model is None:
            continue
        model.fit(x_train, y_train)
        results[model_name] = compute_metrics(y_test, model.predict(x_test))

    return results


def build_valid_dataset() -> tuple[pd.DataFrame, dict[str, dict[str, float]], tuple[float, float, float, float]]:
    attempts = [
        (0.14, 0.014, 0.035, 0.055),
        (0.15, 0.015, 0.040, 0.060),
        (0.16, 0.016, 0.035, 0.070),
        (0.17, 0.017, 0.030, 0.080),
        (0.18, 0.018, 0.025, 0.085),
        (0.19, 0.018, 0.020, 0.090),
        (0.20, 0.020, 0.020, 0.100),
    ]
    best_frame: pd.DataFrame | None = None
    best_results: dict[str, dict[str, float]] | None = None
    best_params = attempts[0]
    target_low = 0.70
    target_high = 0.85

    def target_distance(r2_value: float) -> float:
        if target_low <= r2_value <= target_high:
            return 0.0
        return min(abs(r2_value - target_low), abs(r2_value - target_high))

    for params in attempts:
        noise_scale, outlier_rate, low_spend_rate, seasonal_jitter_scale = params
        frame = generate_dataset(
            noise_scale=noise_scale,
            outlier_rate=outlier_rate,
            low_spend_rate=low_spend_rate,
            seasonal_jitter_scale=seasonal_jitter_scale,
        )
        results = evaluate_dataset(frame)
        ridge_r2 = results["Ridge Regression"]["r2"]
        forest_r2 = results["Random Forest"]["r2"]
        average_distance = (target_distance(ridge_r2) + target_distance(forest_r2)) / 2
        best_average_distance = (
            float("inf")
            if best_results is None
            else (
                target_distance(best_results["Ridge Regression"]["r2"])
                + target_distance(best_results["Random Forest"]["r2"])
            )
            / 2
        )
        if best_results is None or average_distance < best_average_distance:
            best_frame = frame
            best_results = results
            best_params = params
        if target_low <= ridge_r2 <= target_high and target_low <= forest_r2 <= target_high:
            return frame, results, params

    if best_frame is None or best_results is None:
        raise RuntimeError("Dataset generation failed unexpectedly.")
    return best_frame, best_results, best_params


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset, results, params = build_valid_dataset()
    noise_scale, outlier_rate, low_spend_rate, seasonal_jitter_scale = params
    dataset.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved: {OUTPUT_PATH.resolve()}")
    print(f"Rows: {len(dataset)}")
    print(f"Date range: {dataset['date'].min()} to {dataset['date'].max()}")
    print(f"Duplicate dates: {int(dataset['date'].duplicated().sum())}")
    print(f"Missing values: {int(dataset.isna().sum().sum())}")
    print(f"Noise scale used: {noise_scale}")
    print(f"Outlier rate used: {outlier_rate}")
    print(f"Low-spend day rate used: {low_spend_rate}")
    print(f"Seasonal jitter scale used: {seasonal_jitter_scale}")
    print("Evaluation: train on 2020-2023, test on 2024")
    for model_name, metrics in results.items():
        print(
            f"{model_name}: "
            f"MAE={metrics['mae']:.2f}, "
            f"RMSE={metrics['rmse']:.2f}, "
            f"MAPE={metrics['mape']:.2f}%, "
            f"R2={metrics['r2']:.4f}"
        )
    ridge_r2 = results["Ridge Regression"]["r2"]
    forest_r2 = results["Random Forest"]["r2"]
    print(f"Target check: positive realistic Ridge R2 = {0.70 <= ridge_r2 <= 0.85}")
    print(f"Target check: positive realistic Random Forest R2 = {0.70 <= forest_r2 <= 0.85}")
    print(
        "Explanation: The previous dataset scored too high because lag_1 and short rolling averages closely "
        "approximated the target. This version removes lag_1 and rolling_mean_3, increases controlled noise, "
        "adds low-spend days and rare spikes, and validates on the final unseen year."
    )


if __name__ == "__main__":
    main()
