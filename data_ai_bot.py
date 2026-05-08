from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

MIN_INSIGHTS = 3
MAX_INSIGHTS = 5
DEFAULT_INSIGHTS = [
    "Add a few expenses to unlock clearer spending insights.",
    "Track another month to compare your spending pattern.",
    "More expense history will improve future insights.",
]


def generate_ai_insights(summary: dict[str, Any], analysis: dict[str, Any] | None = None) -> list[str]:
    analysis = analysis or {}
    monthly_frame = _build_monthly_frame(summary)
    category_frame = _build_category_frame(summary)
    expense_frame = _build_expense_frame(summary)
    forecast_result = analysis.get("forecast_result", {}) if isinstance(analysis, dict) else {}
    predicted_value = _to_float(forecast_result.get("prediction"))
    threshold_value = _resolve_threshold(monthly_frame, analysis)
    best_accuracy = _to_float(((analysis.get("best_model") or {}).get("accuracy")) if isinstance(analysis, dict) else None)

    insights: list[str] = []

    insights.extend(_build_category_insight(category_frame, summary, expense_frame, monthly_frame))
    insights.extend(_build_month_change_insight(monthly_frame))
    insights.extend(_build_correlation_insight(monthly_frame))
    insights.extend(_build_threshold_insight(monthly_frame, threshold_value, summary))
    insights.extend(_build_forecast_insight(monthly_frame, predicted_value, best_accuracy))
    insights.extend(_build_volatility_insight(monthly_frame))
    insights.extend(_build_savings_insight(category_frame, monthly_frame, predicted_value, threshold_value))

    return _finalize_insights(insights)


def _build_monthly_frame(summary: dict[str, Any]) -> pd.DataFrame:
    monthly_series = summary.get("monthly_series", []) or []
    if not monthly_series:
        return pd.DataFrame(columns=["month", "label", "total"])

    frame = pd.DataFrame(monthly_series).copy()
    if frame.empty:
        return pd.DataFrame(columns=["month", "label", "total"])

    if "month" not in frame.columns:
        frame["month"] = np.arange(len(frame))
    if "label" not in frame.columns:
        frame["label"] = frame["month"].astype(str)

    frame["month"] = frame["month"].astype(str)
    frame["label"] = frame["label"].astype(str)
    frame["total"] = pd.to_numeric(frame.get("total", 0.0), errors="coerce").fillna(0.0)
    frame = frame[frame["total"] >= 0].reset_index(drop=True)
    return frame


def _build_expense_frame(summary: dict[str, Any]) -> pd.DataFrame:
    records = summary.get("records", []) or []
    if not records:
        return pd.DataFrame(columns=["date", "month", "category", "amount"])

    frame = pd.DataFrame(records).copy()
    if frame.empty:
        return pd.DataFrame(columns=["date", "month", "category", "amount"])

    frame = frame[frame.get("entry_type", "Expense").astype(str) == "Expense"].copy()
    if frame.empty:
        return pd.DataFrame(columns=["date", "month", "category", "amount"])

    frame["date"] = pd.to_datetime(frame.get("date"), errors="coerce")
    frame["category"] = frame.get("category", "Other").fillna("Other").astype(str)
    frame["amount"] = pd.to_numeric(frame.get("amount", 0.0), errors="coerce").fillna(0.0)
    frame = frame.dropna(subset=["date"])
    frame = frame[frame["amount"] > 0].copy()
    frame["month"] = frame["date"].dt.strftime("%Y-%m")
    return frame[["date", "month", "category", "amount"]].reset_index(drop=True)


def _build_category_frame(summary: dict[str, Any]) -> pd.DataFrame:
    category_breakdown = summary.get("category_breakdown", []) or []
    if not category_breakdown:
        return pd.DataFrame(columns=["category", "amount"])

    frame = pd.DataFrame(category_breakdown).copy()
    if frame.empty:
        return pd.DataFrame(columns=["category", "amount"])

    frame["category"] = frame.get("category", "Other").fillna("Other").astype(str)
    frame["amount"] = pd.to_numeric(frame.get("amount", 0.0), errors="coerce").fillna(0.0)
    frame = frame[frame["amount"] > 0].sort_values("amount", ascending=False).reset_index(drop=True)
    return frame


def _build_category_insight(
    category_frame: pd.DataFrame,
    summary: dict[str, Any],
    expense_frame: pd.DataFrame,
    monthly_frame: pd.DataFrame,
) -> list[str]:
    if not expense_frame.empty and not monthly_frame.empty:
        latest_month = str(monthly_frame.iloc[-1]["month"])
        latest_label = str(monthly_frame.iloc[-1]["label"])
        latest_expenses = expense_frame[expense_frame["month"] == latest_month]
        if not latest_expenses.empty:
            latest_totals = latest_expenses.groupby("category", as_index=False)["amount"].sum()
            top_row = latest_totals.sort_values("amount", ascending=False).iloc[0]
            top_category = str(top_row["category"])
            return [f"In {latest_label}, your highest spending category was {top_category}."]

    if category_frame.empty:
        return ["Add expense categories regularly to identify your main spending area."]

    total_expense = float(_to_float(summary.get("total_expense"), 0.0) or 0.0)
    top_row = category_frame.iloc[0]
    top_category = str(top_row["category"])
    top_amount = float(top_row["amount"])
    category_share = (top_amount / total_expense) if total_expense > 0 else 0.0

    if category_share >= 0.4:
        return [f"Highest spending is concentrated in the {top_category} category."]

    return [f"Highest spending is in the {top_category} category."]


def _build_month_change_insight(monthly_frame: pd.DataFrame) -> list[str]:
    if len(monthly_frame) < 2:
        return ["Track one more month of expenses to compare changes over time."]

    current_total = float(monthly_frame.iloc[-1]["total"])
    previous_total = float(monthly_frame.iloc[-2]["total"])
    current_label = str(monthly_frame.iloc[-1]["label"])
    previous_label = str(monthly_frame.iloc[-2]["label"])
    if previous_total <= 0:
        return [f"{current_label} is your first comparable month of expense tracking."]

    change_ratio = (current_total - previous_total) / previous_total
    if change_ratio > 0.03:
        return [f"Expenses increased in {current_label} compared to {previous_label}."]
    if change_ratio < -0.03:
        return [f"Expenses decreased in {current_label} compared to {previous_label}."]
    return [f"Expenses in {current_label} stayed close to {previous_label}."]


def _build_correlation_insight(monthly_frame: pd.DataFrame) -> list[str]:
    if len(monthly_frame) < 3:
        return []

    start_label = str(monthly_frame.iloc[0]["label"])
    end_label = str(monthly_frame.iloc[-1]["label"])
    totals = monthly_frame["total"].to_numpy(dtype=float)
    index_values = np.arange(len(totals), dtype=float)
    correlation_matrix = np.corrcoef(index_values, totals)
    correlation_value = float(correlation_matrix[0, 1]) if correlation_matrix.shape == (2, 2) else 0.0

    if np.isnan(correlation_value):
        return []
    if correlation_value >= 0.65:
        return [f"Your spending trend moved upward from {start_label} to {end_label}."]
    if correlation_value <= -0.65:
        return [f"Your spending trend moved downward from {start_label} to {end_label}."]
    if abs(correlation_value) <= 0.2:
        return [f"Your monthly spending pattern looks stable through {end_label}."]
    return [f"Your spending pattern changed between {start_label} and {end_label}."]


def _build_threshold_insight(monthly_frame: pd.DataFrame, threshold_value: float | None, summary: dict[str, Any]) -> list[str]:
    if monthly_frame.empty:
        return []

    current_total = float(monthly_frame.iloc[-1]["total"])
    current_label = str(monthly_frame.iloc[-1]["label"])
    monthly_mean = float(monthly_frame["total"].mean())
    monthly_std = float(monthly_frame["total"].std(ddof=0)) if len(monthly_frame) > 1 else 0.0
    upper_band = threshold_value if threshold_value is not None else monthly_mean + monthly_std

    if current_total > upper_band and upper_band > 0:
        return [f"{current_label} spending is above your usual range."]

    if summary.get("overspending"):
        return ["Your expenses are currently higher than your income."]

    return []


def _build_forecast_insight(
    monthly_frame: pd.DataFrame,
    predicted_value: float | None,
    best_accuracy: float | None,
) -> list[str]:
    if predicted_value is None:
        return ["More expense history is needed before a budget estimate can be shown."]

    next_label = _next_month_label(monthly_frame)
    current_label = str(monthly_frame.iloc[-1]["label"]) if not monthly_frame.empty else "the latest month"
    insights = [f"A planning estimate is available for {next_label}."]
    current_total = float(monthly_frame.iloc[-1]["total"]) if not monthly_frame.empty else None

    if current_total is not None and current_total > 0:
        if predicted_value > current_total * 1.05:
            insights.append(f"The {next_label} estimate is higher than {current_label} spending.")
        elif predicted_value < current_total * 0.95:
            insights.append(f"The {next_label} estimate is lower than {current_label} spending.")

    if best_accuracy is not None:
        if best_accuracy >= 0.75:
            insights.append("Your recent spending pattern looks consistent.")
        elif best_accuracy < 0.55:
            insights.append("Your spending pattern has been irregular recently.")

    return insights


def _build_volatility_insight(monthly_frame: pd.DataFrame) -> list[str]:
    if len(monthly_frame) < 3:
        return []

    totals = monthly_frame["total"].to_numpy(dtype=float)
    mean_value = float(np.mean(totals))
    if mean_value <= 0:
        return []

    volatility_ratio = float(np.std(totals, ddof=0) / mean_value)
    end_label = str(monthly_frame.iloc[-1]["label"])
    if volatility_ratio >= 0.35:
        return [f"Spending up to {end_label} changes a lot from month to month."]
    if volatility_ratio <= 0.15:
        return [f"Spending up to {end_label} looks steady month to month."]
    return [f"Spending up to {end_label} shows moderate month-to-month variation."]


def _build_savings_insight(
    category_frame: pd.DataFrame,
    monthly_frame: pd.DataFrame,
    predicted_value: float | None,
    threshold_value: float | None,
) -> list[str]:
    if category_frame.empty:
        return ["Regular expense entries will help generate better savings suggestions."]

    top_row = category_frame.iloc[0]
    top_category = str(top_row["category"])
    top_amount = float(top_row["amount"])

    base_target = max(top_amount * 0.1, 250.0)
    if not monthly_frame.empty:
        current_total = float(monthly_frame.iloc[-1]["total"])
        base_target = max(base_target, current_total * 0.05)
    if predicted_value is not None and threshold_value is not None and predicted_value > threshold_value:
        base_target = max(base_target, (predicted_value - threshold_value) * 0.25)

    savings_target = _round_to_nearest_50(min(base_target, max(top_amount, 250.0)))
    _ = savings_target
    if not monthly_frame.empty:
        latest_label = str(monthly_frame.iloc[-1]["label"])
        return [f"Consider reducing {top_category.lower()} spending after {latest_label} to improve your balance."]
    return [f"Consider reducing {top_category.lower()} spending to improve your balance."]


def _next_month_label(monthly_frame: pd.DataFrame) -> str:
    if monthly_frame.empty:
        return "the next month"

    latest_month = pd.to_datetime(str(monthly_frame.iloc[-1]["month"]), errors="coerce")
    if pd.isna(latest_month):
        return "the next month"

    return (latest_month + pd.DateOffset(months=1)).strftime("%b %Y")


def _resolve_threshold(monthly_frame: pd.DataFrame, analysis: dict[str, Any]) -> float | None:
    threshold_value = _to_float(analysis.get("threshold")) if isinstance(analysis, dict) else None
    if threshold_value is not None and threshold_value > 0:
        return threshold_value

    if monthly_frame.empty:
        return None

    totals = monthly_frame["total"].to_numpy(dtype=float)
    mean_value = float(np.mean(totals))
    std_value = float(np.std(totals, ddof=0)) if len(totals) > 1 else 0.0
    resolved = mean_value + std_value
    return resolved if resolved > 0 else None


def _finalize_insights(raw_insights: list[str]) -> list[str]:
    normalized: list[str] = []
    for raw in raw_insights:
        text = str(raw).strip()
        if not text:
            continue
        if text[-1] not in ".!?":
            text = f"{text}."
        if text not in normalized:
            normalized.append(text)
        if len(normalized) >= MAX_INSIGHTS:
            break

    for fallback in DEFAULT_INSIGHTS:
        if len(normalized) >= MIN_INSIGHTS:
            break
        if fallback not in normalized:
            normalized.append(fallback)

    return normalized[:MAX_INSIGHTS]


def _round_to_nearest_50(value: float) -> float:
    rounded = round(float(value) / 50.0) * 50.0
    return max(50.0, rounded)


def _to_float(value: Any, default: float | None = None) -> float | None:
    try:
        if value is None or value == "":
            return default
        numeric_value = float(value)
        if np.isnan(numeric_value):
            return default
        return numeric_value
    except (TypeError, ValueError):
        return default
