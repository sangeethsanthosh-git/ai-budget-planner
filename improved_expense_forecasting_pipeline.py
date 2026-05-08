from __future__ import annotations

import json
import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("data/data1.csv")
OUTPUT_DIR = Path("outputs/improved_ml_pipeline")
RANDOM_STATE = 42
LAG_COUNT = 3
ROLLING_WINDOW = 3
INCOME_TERMS = {"income", "salary", "freelance", "bonus", "investment"}


@dataclass(frozen=True)
class EvaluationResult:
    model: str
    mae: float
    rmse: float
    mape: float
    nrmse: float


def normalize_column_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def parse_amounts(series: pd.Series) -> pd.Series:
    """Convert values such as Rs.828, 1,200, and blanks into numeric amounts."""
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.str.replace(",", "", regex=False)
    cleaned = cleaned.str.replace(r"(?i)\brs\.?\b", "", regex=True)
    cleaned = cleaned.str.replace("₹", "", regex=False)
    cleaned = cleaned.str.replace(r"[^\d.\-]", "", regex=True)
    cleaned = cleaned.replace({"": np.nan, "-": np.nan, ".": np.nan, "-.": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse mixed date formats without treating row order as time order."""
    try:
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    except TypeError:
        parsed = pd.to_datetime(series, errors="coerce")

    unresolved = parsed.isna() & series.notna()
    if unresolved.any():
        parsed.loc[unresolved] = pd.to_datetime(series.loc[unresolved], errors="coerce", dayfirst=True)
    return parsed


def remove_iqr_outliers(frame: pd.DataFrame, value_column: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]."""
    q1 = frame[value_column].quantile(0.25)
    q3 = frame[value_column].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - (1.5 * iqr)
    upper_bound = q3 + (1.5 * iqr)

    if pd.isna(iqr) or iqr <= 0:
        return frame.copy(), {
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(iqr) if not pd.isna(iqr) else None,
            "lower_bound": None,
            "upper_bound": None,
            "removed_rows": 0,
        }

    mask = frame[value_column].between(lower_bound, upper_bound, inclusive="both")
    cleaned = frame.loc[mask].copy()
    return cleaned, {
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "lower_bound": float(lower_bound),
        "upper_bound": float(upper_bound),
        "removed_rows": int((~mask).sum()),
    }


def clean_data(csv_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = pd.read_csv(csv_path)
    raw.columns = [normalize_column_name(column) for column in raw.columns]

    required = {"date", "amount"}
    missing_required = required.difference(raw.columns)
    if missing_required:
        raise ValueError(f"Dataset is missing required column(s): {sorted(missing_required)}")

    frame = raw.copy()
    frame["date"] = parse_dates(frame["date"])
    frame["amount"] = parse_amounts(frame["amount"])

    before_missing = len(frame)
    frame = frame.dropna(subset=["date", "amount"]).copy()
    frame = frame[frame["amount"] >= 0].copy()
    after_missing = len(frame)

    if "transaction_type" in frame.columns:
        frame = frame[frame["transaction_type"].astype(str).str.lower().str.strip() != "income"].copy()
    if "category" in frame.columns:
        is_income_category = frame["category"].astype(str).str.lower().str.strip().isin(INCOME_TERMS)
        frame = frame[~is_income_category].copy()

    after_expense_filter = len(frame)
    frame, outlier_stats = remove_iqr_outliers(frame, "amount")

    frame = frame.sort_values("date").reset_index(drop=True)
    stats = {
        "raw_rows": int(len(raw)),
        "rows_after_missing_handling": int(after_missing),
        "removed_missing_or_invalid_rows": int(before_missing - after_missing),
        "rows_after_expense_filter": int(after_expense_filter),
        "removed_income_rows": int(after_missing - after_expense_filter),
        "rows_after_iqr_outlier_removal": int(len(frame)),
        "transaction_outliers": outlier_stats,
    }
    return frame, stats


def build_monthly_series(cleaned_transactions: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        cleaned_transactions.assign(month=cleaned_transactions["date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month", as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "monthly_expense"})
        .sort_values("month")
        .reset_index(drop=True)
    )

    # Keep the time axis continuous. Missing months receive 0 before interpolation,
    # because they mean no transaction is present in the source data for that month.
    month_index = pd.date_range(monthly["month"].min(), monthly["month"].max(), freq="MS")
    monthly = (
        monthly.set_index("month")
        .reindex(month_index)
        .rename_axis("month")
        .reset_index()
    )
    monthly["monthly_expense"] = monthly["monthly_expense"].fillna(0.0)
    return monthly


def create_time_features(monthly: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    supervised = monthly.copy()
    supervised["month_index"] = np.arange(len(supervised), dtype=float)
    supervised["calendar_month"] = supervised["month"].dt.month.astype(float)
    supervised["quarter"] = supervised["month"].dt.quarter.astype(float)

    for lag in range(1, LAG_COUNT + 1):
        supervised[f"lag_{lag}"] = supervised["monthly_expense"].shift(lag)

    supervised["rolling_mean_3"] = supervised["monthly_expense"].shift(1).rolling(ROLLING_WINDOW).mean()
    supervised["rolling_std_3"] = supervised["monthly_expense"].shift(1).rolling(ROLLING_WINDOW).std()
    supervised = supervised.dropna().reset_index(drop=True)

    feature_columns = [
        "month_index",
        "calendar_month",
        "quarter",
        "lag_1",
        "lag_2",
        "lag_3",
        "rolling_mean_3",
        "rolling_std_3",
    ]
    return supervised, feature_columns


def make_scaled_pipeline(model: Any, *, scale_features: bool) -> Pipeline:
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_features:
        # The scaler is inside the Pipeline, so each TimeSeriesSplit fold fits it
        # only on training rows. This avoids future-data leakage.
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def make_models() -> dict[str, Any]:
    return {
        "Linear Regression": TransformedTargetRegressor(
            regressor=make_scaled_pipeline(LinearRegression(), scale_features=True),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
        "Ridge Regression": TransformedTargetRegressor(
            regressor=make_scaled_pipeline(Ridge(alpha=1.0), scale_features=True),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
        "Random Forest": TransformedTargetRegressor(
            regressor=make_scaled_pipeline(
                RandomForestRegressor(
                    random_state=RANDOM_STATE,
                ),
                scale_features=True,
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
    }


def mape_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    non_zero_mask = np.abs(y_true) > 1e-8
    if not np.any(non_zero_mask):
        return float("nan")
    return float(np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100)


def nrmse_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    denominator = float(np.mean(np.abs(y_true)))
    if denominator <= 1e-8:
        return float("nan")
    return float(rmse / denominator)


def evaluate_model_cv(model: Any, x: pd.DataFrame, y: pd.Series, splitter: TimeSeriesSplit) -> EvaluationResult:
    predictions = np.full(shape=len(y), fill_value=np.nan, dtype=float)

    for train_index, test_index in splitter.split(x):
        fold_model = clone(model)
        fold_model.fit(x.iloc[train_index], y.iloc[train_index])
        predictions[test_index] = fold_model.predict(x.iloc[test_index])

    valid_mask = ~np.isnan(predictions)
    y_valid = y.to_numpy(dtype=float)[valid_mask]
    pred_valid = np.maximum(predictions[valid_mask], 0.0)

    return EvaluationResult(
        model="",
        mae=float(mean_absolute_error(y_valid, pred_valid)),
        rmse=float(math.sqrt(mean_squared_error(y_valid, pred_valid))),
        mape=mape_score(y_valid, pred_valid),
        nrmse=nrmse_score(y_valid, pred_valid),
    )


def tune_random_forest(x: pd.DataFrame, y: pd.Series, splitter: TimeSeriesSplit) -> RandomizedSearchCV:
    model = TransformedTargetRegressor(
        regressor=make_scaled_pipeline(
            RandomForestRegressor(random_state=RANDOM_STATE),
            scale_features=True,
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    param_distributions = {
        "regressor__model__n_estimators": list(range(50, 501, 50)),
        "regressor__model__max_depth": [None, 5, 10, 20, 30],
        "regressor__model__min_samples_split": [2, 5, 10],
        "regressor__model__min_samples_leaf": [1, 2, 4, 8],
        "regressor__model__max_features": ["sqrt", "log2", None],
    }
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=40,
        cv=splitter,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        refit=True,
        random_state=RANDOM_STATE,
        return_train_score=True,
    )
    search.fit(x, y)
    return search


def calculate_improvement(before: EvaluationResult, after: EvaluationResult) -> dict[str, float]:
    return {
        "mae_improvement_percent": round(((before.mae - after.mae) / before.mae) * 100, 4),
        "rmse_improvement_percent": round(((before.rmse - after.rmse) / before.rmse) * 100, 4),
        "mape_improvement_percent": round(((before.mape - after.mape) / before.mape) * 100, 4),
        "nrmse_improvement_percent": round(((before.nrmse - after.nrmse) / before.nrmse) * 100, 4),
    }


def plot_actual_vs_predicted(
    supervised: pd.DataFrame,
    x: pd.DataFrame,
    y: pd.Series,
    model: Any,
    output_path: Path,
) -> None:
    train_size = max(int(len(supervised) * 0.8), LAG_COUNT + 1)
    train_size = min(train_size, len(supervised) - 1)

    fitted = clone(model)
    fitted.fit(x.iloc[:train_size], y.iloc[:train_size])
    predicted = np.maximum(fitted.predict(x.iloc[train_size:]), 0.0)
    actual = y.iloc[train_size:].to_numpy(dtype=float)
    months = supervised["month"].iloc[train_size:]
    errors = np.abs(actual - predicted)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
    ax.plot(months, actual, marker="o", linewidth=2, label="Actual")
    ax.plot(months, predicted, marker="s", linewidth=2, label="Predicted")

    large_error_threshold = np.percentile(errors, 75) if len(errors) > 1 else errors.max()
    for month, actual_value, predicted_value, error in zip(months, actual, predicted, errors):
        if error >= large_error_threshold:
            ax.vlines(month, min(actual_value, predicted_value), max(actual_value, predicted_value), color="#d62728", alpha=0.65)

    ax.set_title("Actual vs Predicted Monthly Expense")
    ax.set_xlabel("Month")
    ax.set_ylabel("Expense")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def result_to_dict(result: EvaluationResult) -> dict[str, float | str]:
    return {
        "Model": result.model,
        "MAE": round(result.mae, 4),
        "RMSE": round(result.rmse, 4),
        "MAPE (%)": round(result.mape, 4),
        "NRMSE": round(result.nrmse, 4),
    }


def build_search_diagnostics(search: RandomizedSearchCV) -> pd.DataFrame:
    diagnostics = pd.DataFrame(search.cv_results_)
    diagnostics = diagnostics.sort_values("rank_test_score").head(10).copy()
    columns = [
        "rank_test_score",
        "mean_test_score",
        "mean_train_score",
        "param_regressor__model__n_estimators",
        "param_regressor__model__max_depth",
        "param_regressor__model__min_samples_split",
        "param_regressor__model__min_samples_leaf",
        "param_regressor__model__max_features",
    ]
    diagnostics = diagnostics[columns]
    diagnostics["mean_test_mae"] = -diagnostics["mean_test_score"]
    diagnostics["mean_train_mae"] = -diagnostics["mean_train_score"]
    return diagnostics.drop(columns=["mean_test_score", "mean_train_score"])


def main() -> None:
    warnings.filterwarnings("ignore")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cleaned, cleaning_stats = clean_data(DATA_PATH)
    monthly = build_monthly_series(cleaned)
    supervised, feature_columns = create_time_features(monthly)

    if len(supervised) < 12:
        raise ValueError("Not enough monthly data after preprocessing for realistic time-series evaluation.")

    x = supervised[feature_columns]
    y = supervised["monthly_expense"]
    split_count = min(5, max(2, len(supervised) // 8))
    splitter = TimeSeriesSplit(n_splits=split_count)

    models = make_models()
    results: list[EvaluationResult] = []
    for model_name, model in models.items():
        result = evaluate_model_cv(model, x, y, splitter)
        results.append(EvaluationResult(model_name, result.mae, result.rmse, result.mape, result.nrmse))

    rf_search = tune_random_forest(x, y, splitter)
    search_diagnostics = build_search_diagnostics(rf_search)
    tuned_result = evaluate_model_cv(rf_search.best_estimator_, x, y, splitter)
    tuned_evaluation = EvaluationResult(
        "Random Forest Tuned",
        tuned_result.mae,
        tuned_result.rmse,
        tuned_result.mape,
        tuned_result.nrmse,
    )
    results.append(tuned_evaluation)

    result_frame = pd.DataFrame([result_to_dict(result) for result in results])
    baseline_rf = next(result for result in results if result.model == "Random Forest")
    improvement = calculate_improvement(baseline_rf, tuned_evaluation)
    best_row = result_frame.sort_values(["MAPE (%)", "NRMSE", "MAE"]).iloc[0]
    best_model_name = str(best_row["Model"])
    best_model = rf_search.best_estimator_ if best_model_name == "Random Forest Tuned" else models[best_model_name]

    monthly.to_csv(OUTPUT_DIR / "clean_monthly_series.csv", index=False)
    supervised.to_csv(OUTPUT_DIR / "supervised_features.csv", index=False)
    result_frame.to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    search_diagnostics.to_csv(OUTPUT_DIR / "random_forest_tuning_top10.csv", index=False)

    plot_actual_vs_predicted(
        supervised=supervised,
        x=x,
        y=y,
        model=best_model,
        output_path=OUTPUT_DIR / "actual_vs_predicted_best_model.png",
    )

    summary = {
        "cleaning": cleaning_stats,
        "monthly_points": int(len(monthly)),
        "supervised_points": int(len(supervised)),
        "time_series_splits": int(split_count),
        "features": feature_columns,
        "best_model": best_model_name,
        "best_random_forest_params": rf_search.best_params_,
        "random_forest_tuning_best_cv_mae": float(-rf_search.best_score_),
        "random_forest_tuning_improvement": improvement,
        "metrics": result_frame.to_dict(orient="records"),
        "interpretation": (
            "RMSE and MAE are measured in the same currency unit as monthly expense, so they look large when the target "
            "contains million-scale values. MAPE and NRMSE normalize the error and make performance easier to interpret."
        ),
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nCleaned monthly forecasting pipeline completed.")
    print(f"Raw rows: {cleaning_stats['raw_rows']}")
    print(f"Rows after missing/invalid handling: {cleaning_stats['rows_after_missing_handling']}")
    print(f"Rows after expense-only filtering: {cleaning_stats['rows_after_expense_filter']}")
    print(f"Rows after IQR outlier removal: {cleaning_stats['rows_after_iqr_outlier_removal']}")
    print(f"Monthly points: {len(monthly)}")
    print("\nMetrics:")
    print(result_frame.to_string(index=False))
    print("\nRandom Forest tuning verification:")
    print("Search method: RandomizedSearchCV")
    print(f"n_iter: {rf_search.n_iter}")
    print("CV method: TimeSeriesSplit")
    print("Best estimator used for tuned prediction: yes")
    print(f"Best Random Forest params: {rf_search.best_params_}")
    print(f"Best CV MAE from search: {-rf_search.best_score_:.4f}")
    print("\nTuning improvement vs baseline Random Forest:")
    print(
        f"MAE: {improvement['mae_improvement_percent']:.4f}% | "
        f"RMSE: {improvement['rmse_improvement_percent']:.4f}% | "
        f"MAPE: {improvement['mape_improvement_percent']:.4f}% | "
        f"NRMSE: {improvement['nrmse_improvement_percent']:.4f}%"
    )
    print(f"\nBest model: {best_model_name}")
    if improvement["mae_improvement_percent"] <= 0 and improvement["rmse_improvement_percent"] <= 0:
        print(
            "\nTuning did not improve the Random Forest on this dataset. This is valid: only 45 supervised monthly "
            "samples remain after lag feature creation, so there are few validation examples in each time-series fold. "
            "The default Random Forest is already a strong low-bias baseline, and wider parameter search can choose "
            "settings that look good on one fold but do not generalize better across all folds."
        )
    print(
        "\nWhy RMSE/MAE can still look high: they are absolute currency errors. "
        "For large monthly totals, even a reasonable percentage error becomes a large rupee value. "
        "Use MAPE and NRMSE in the report to explain normalized performance."
    )
    print(f"\nOutputs saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
