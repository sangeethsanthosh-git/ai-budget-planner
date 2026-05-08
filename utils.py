from __future__ import annotations

import csv
import math
import os
from collections import defaultdict
from datetime import date, datetime
from typing import Any

try:
    import pandas as pd

    PANDAS_AVAILABLE = True
except Exception:
    pd = None
    PANDAS_AVAILABLE = False


DATE_INPUT_FORMAT = "%Y-%m-%d"
DISPLAY_DATE_FORMAT = "%d %b %Y"

INCOME_CATEGORIES = [
    "Salary",
    "Freelance",
    "Bonus",
    "Investment",
]

EXPENSE_CATEGORIES = [
    "Food",
    "Rent",
    "Transport",
    "Utilities",
    "Entertainment",
    "Healthcare",
    "Education",
    "Shopping",
    "Travel",
    "Bills",
    "Other",
]

ALLOWED_CATEGORIES = INCOME_CATEGORIES + EXPENSE_CATEGORIES
CATEGORY_LOOKUP = {category.lower(): category for category in ALLOWED_CATEGORIES}

PAYMENT_MODES = [
    "Cash",
    "Card",
    "UPI",
    "Net Banking",
    "Wallet",
    "Imported",
]
PAYMENT_MODE_LOOKUP = {mode.lower(): mode for mode in PAYMENT_MODES}

SUPPORTED_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%m-%d-%Y",
    "%d.%m.%Y",
)


def safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_date(value: Any) -> date | None:
    if value is None or value == "":
        return None

    if isinstance(value, date) and not isinstance(value, datetime):
        return value

    if isinstance(value, datetime):
        return value.date()

    if hasattr(value, "to_pydatetime"):
        try:
            return value.to_pydatetime().date()
        except Exception:
            return None

    text = str(value).strip()
    if not text:
        return None

    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        pass

    for fmt in SUPPORTED_DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue

    return None


def normalize_category(value: Any) -> str | None:
    if value is None:
        return None

    cleaned = " ".join(str(value).strip().split())
    if not cleaned:
        return None

    return CATEGORY_LOOKUP.get(cleaned.lower())


def normalize_payment_mode(value: Any) -> str | None:
    if value is None:
        return None

    cleaned = " ".join(str(value).strip().split())
    if not cleaned:
        return None

    return PAYMENT_MODE_LOOKUP.get(cleaned.lower())


def is_income_category(category: str | None) -> bool:
    if not category:
        return False
    return category in INCOME_CATEGORIES


def get_entry_type(category: str | None) -> str:
    return "Income" if is_income_category(category) else "Expense"


def format_currency(value: Any) -> str:
    amount = safe_float(value, 0.0) or 0.0
    return f"Rs {amount:,.2f}"


def calculate_metrics(actual_values: list[float], predicted_values: list[float]) -> dict[str, float | None]:
    if not actual_values or not predicted_values or len(actual_values) != len(predicted_values):
        return {"mae": None, "rmse": None, "r2": None}

    count = len(actual_values)
    mae = sum(abs(actual - predicted) for actual, predicted in zip(actual_values, predicted_values)) / count
    mse = sum((actual - predicted) ** 2 for actual, predicted in zip(actual_values, predicted_values)) / count
    rmse = math.sqrt(mse)

    if count < 2:
        r2 = None
    else:
        mean_actual = sum(actual_values) / count
        total_variation = sum((actual - mean_actual) ** 2 for actual in actual_values)
        residual_variation = sum((actual - predicted) ** 2 for actual, predicted in zip(actual_values, predicted_values))
        r2 = None if total_variation == 0 else 1 - (residual_variation / total_variation)

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4) if r2 is not None else None,
    }


def validate_transaction_form(form_data: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []

    raw_date = form_data.get("date", "")
    raw_category = form_data.get("category", "")
    raw_amount = form_data.get("amount", "")
    raw_payment_mode = form_data.get("payment_mode", "")

    parsed_date = parse_date(raw_date)
    if parsed_date is None:
        errors.append("Please enter a valid date.")
    elif parsed_date > date.today():
        errors.append("Future dates are not allowed.")

    category = normalize_category(raw_category)
    if category is None:
        errors.append("Please choose a valid category from the list.")

    amount = safe_float(raw_amount)
    if amount is None:
        errors.append("Please enter a valid numeric amount.")
    elif amount <= 0:
        errors.append("Amount must be greater than zero.")

    payment_mode = normalize_payment_mode(raw_payment_mode)
    if payment_mode is None:
        errors.append("Please select a valid payment mode.")

    cleaned = {
        "date": parsed_date.strftime(DATE_INPUT_FORMAT) if parsed_date else str(raw_date).strip(),
        "category": category or str(raw_category).strip(),
        "amount": round(amount, 2) if amount is not None else raw_amount,
        "payment_mode": payment_mode or str(raw_payment_mode).strip(),
    }
    return cleaned, errors


def serialize_expense(expense: dict[str, Any]) -> dict[str, Any]:
    parsed_date = parse_date(expense.get("date"))
    category = normalize_category(expense.get("category")) or "Other"
    amount = safe_float(expense.get("amount"), 0.0) or 0.0
    payment_mode = normalize_payment_mode(expense.get("payment_mode")) or "Imported"

    return {
        "id": expense.get("id"),
        "date": parsed_date.strftime(DATE_INPUT_FORMAT) if parsed_date else "",
        "display_date": parsed_date.strftime(DISPLAY_DATE_FORMAT) if parsed_date else "Invalid date",
        "category": category,
        "amount": round(amount, 2),
        "payment_mode": payment_mode,
        "entry_type": get_entry_type(category),
    }


def summarize_transactions(records: list[dict[str, Any]]) -> dict[str, Any]:
    normalized_records = [serialize_expense(record) for record in records if record]
    normalized_records = [record for record in normalized_records if record["date"]]
    normalized_records.sort(key=lambda item: item["date"])

    total_income = 0.0
    total_expense = 0.0
    category_totals: defaultdict[str, float] = defaultdict(float)
    monthly_expense_totals: defaultdict[str, float] = defaultdict(float)

    for record in normalized_records:
        amount = record["amount"]
        if record["entry_type"] == "Income":
            total_income += amount
        else:
            total_expense += amount
            category_totals[record["category"]] += amount
            monthly_expense_totals[record["date"][:7]] += amount

    monthly_series = []
    for month_key in sorted(monthly_expense_totals):
        label = datetime.strptime(month_key, "%Y-%m").strftime("%b %Y")
        monthly_series.append(
            {
                "month": month_key,
                "label": label,
                "total": round(monthly_expense_totals[month_key], 2),
            }
        )

    return {
        "total_income": round(total_income, 2),
        "total_expense": round(total_expense, 2),
        "balance": round(total_income - total_expense, 2),
        "overspending": total_expense > total_income and total_income > 0,
        "records": list(reversed(normalized_records)),
        "recent_records": list(reversed(normalized_records[-5:])),
        "category_breakdown": [
            {"category": category, "amount": round(amount, 2)}
            for category, amount in sorted(category_totals.items(), key=lambda item: item[1], reverse=True)
        ],
        "monthly_series": monthly_series,
        "empty": len(normalized_records) == 0,
    }


def build_monthly_expense_series(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = summarize_transactions(records)
    return summary["monthly_series"]


def build_spending_insights(summary: dict[str, Any], increase_threshold: float = 15.0) -> list[str]:
    insights: list[str] = []
    monthly_series = summary.get("monthly_series", [])
    records = summary.get("records", [])
    expense_records = [record for record in records if record.get("entry_type") == "Expense"]

    if not expense_records:
        return ["Add a few expenses to start receiving spending insights."]

    latest_month_key = expense_records[0]["date"][:7]
    latest_month_label = datetime.strptime(latest_month_key, "%Y-%m").strftime("%B")
    latest_category_totals: defaultdict[str, float] = defaultdict(float)
    for record in expense_records:
        if record["date"][:7] == latest_month_key:
            latest_category_totals[record["category"]] += record["amount"]

    if latest_category_totals:
        top_category, top_amount = max(latest_category_totals.items(), key=lambda item: item[1])
        suggested_saving = min(max(top_amount * 0.1, 250.0), 1000.0)
        suggested_saving = round(suggested_saving / 50) * 50
        insights.append(f"You spent most on {top_category} in {latest_month_label}.")
        insights.append(f"Try reducing {top_category.lower()} spending to save {format_currency(suggested_saving)}.")

    if len(monthly_series) >= 2:
        current_total = float(monthly_series[-1]["total"])
        previous_total = float(monthly_series[-2]["total"])

        if previous_total > 0:
            change_percent = ((current_total - previous_total) / previous_total) * 100
            if change_percent > 0:
                insights.insert(1, f"Your expenses increased by {abs(change_percent):.0f}% compared to last month.")
            elif change_percent < 0:
                insights.insert(1, f"Your expenses decreased by {abs(change_percent):.0f}% compared to last month.")
            else:
                insights.insert(1, "Your spending stayed nearly the same as last month.")

            if change_percent > increase_threshold:
                insights.append("Your spending rose sharply this month. Review non-essential expenses before the next bill cycle.")
        elif current_total > 0:
            insights.insert(1, "This is your first month with tracked expenses.")
    else:
        insights.insert(1, "Track one more month to unlock month-to-month spending changes.")

    if summary.get("overspending"):
        insights.append("Your total expenses are higher than your income right now. Try trimming optional spending this month.")

    return insights[:4]


def build_budget_snapshot(summary: dict[str, Any], monthly_budget: Any) -> dict[str, Any]:
    budget_value = safe_float(monthly_budget)
    current_month_total = 0.0
    monthly_series = summary.get("monthly_series", [])
    if monthly_series:
        current_month_total = safe_float(monthly_series[-1].get("total"), 0.0) or 0.0

    snapshot = {
        "has_budget": budget_value is not None and budget_value > 0,
        "monthly_budget": round(budget_value, 2) if budget_value is not None and budget_value > 0 else None,
        "current_month_total": round(current_month_total, 2),
        "remaining": None,
        "progress_percent": 0,
        "status": "No budget set",
        "status_tone": "neutral",
    }

    if not snapshot["has_budget"]:
        return snapshot

    remaining = round(snapshot["monthly_budget"] - snapshot["current_month_total"], 2)
    progress_percent = 0 if snapshot["monthly_budget"] <= 0 else (snapshot["current_month_total"] / snapshot["monthly_budget"]) * 100
    snapshot["remaining"] = remaining
    snapshot["progress_percent"] = max(0, min(round(progress_percent), 100))

    if snapshot["current_month_total"] > snapshot["monthly_budget"]:
        snapshot["status"] = "Budget exceeded"
        snapshot["status_tone"] = "danger"
    elif progress_percent >= 85:
        snapshot["status"] = "Close to budget limit"
        snapshot["status_tone"] = "warning"
    else:
        snapshot["status"] = "Budget on track"
        snapshot["status_tone"] = "success"

    return snapshot


def load_dataset_records(csv_path: str) -> tuple[list[dict[str, Any]], str, bool]:
    if not os.path.exists(csv_path):
        return [], "Sample dataset not found.", False

    try:
        if PANDAS_AVAILABLE:
            data_frame = pd.read_csv(csv_path)
            column_lookup = {str(column).strip().lower(): column for column in data_frame.columns}
            required_columns = {"date", "category", "amount"}
            if not required_columns.issubset(column_lookup):
                return [], "Dataset format invalid. Started with an empty database.", False

            working_frame = data_frame[
                [column_lookup["date"], column_lookup["category"], column_lookup["amount"]]
            ].copy()
            working_frame.columns = ["date", "category", "amount"]
            working_frame["date"] = working_frame["date"].apply(parse_date)
            working_frame["category"] = working_frame["category"].apply(normalize_category)
            working_frame["amount"] = working_frame["amount"].apply(safe_float)
            working_frame = working_frame.dropna(subset=["date", "category", "amount"])
            working_frame = working_frame[working_frame["amount"] >= 0]

            records = [
                {
                    "date": row["date"].strftime(DATE_INPUT_FORMAT),
                    "category": row["category"],
                    "amount": round(float(row["amount"]), 2),
                    "payment_mode": "Imported",
                }
                for _, row in working_frame.iterrows()
            ]
        else:
            with open(csv_path, "r", encoding="utf-8-sig", newline="") as csv_file:
                reader = csv.DictReader(csv_file)
                if reader.fieldnames is None:
                    return [], "Dataset is empty. Started with an empty database.", False

                column_lookup = {str(column).strip().lower(): column for column in reader.fieldnames}
                required_columns = {"date", "category", "amount"}
                if not required_columns.issubset(column_lookup):
                    return [], "Dataset format invalid. Started with an empty database.", False

                records = []
                for row in reader:
                    parsed_date = parse_date(row.get(column_lookup["date"]))
                    category = normalize_category(row.get(column_lookup["category"]))
                    amount = safe_float(row.get(column_lookup["amount"]))
                    if parsed_date is None or category is None or amount is None or amount < 0:
                        continue

                    records.append(
                        {
                            "date": parsed_date.strftime(DATE_INPUT_FORMAT),
                            "category": category,
                            "amount": round(amount, 2),
                            "payment_mode": "Imported",
                        }
                    )
    except Exception:
        return [], "Dataset could not be processed. Started with an empty database.", False

    if not records:
        return [], "Dataset has no valid rows. Started with an empty database.", False

    return records, f"Loaded {len(records)} valid row(s) from sample dataset.", True
