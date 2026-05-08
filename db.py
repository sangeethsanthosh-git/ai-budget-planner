from __future__ import annotations

import os
import re
import sqlite3
from collections import Counter
from datetime import datetime
from typing import Any

import pandas as pd
from dateutil import parser as date_parser
from werkzeug.security import generate_password_hash

from utils import serialize_expense


BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, "budget_planner.db")
MEMORY_DATABASE_URI = "file:budget_planner_safe?mode=memory&cache=shared"
USE_MEMORY_DATABASE = False
MEMORY_KEEPALIVE_CONNECTION: sqlite3.Connection | None = None
SAMPLE_USERNAME = "neha"
LEGACY_SAMPLE_USERNAME = "demo"
SAMPLE_PASSWORD = "demo123"
DATASET_PATHS = [
    os.path.join(BASE_DIR, "data", "data1.csv"),
]
INCOME_TERMS = {"income", "salary", "freelance", "bonus", "investment", "others"}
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
PAYMENT_MODE_ALIASES = {
    "cash": "Cash",
    "csh": "Cash",
    "card": "Card",
    "crd": "Card",
    "creditcard": "Card",
    "debitcard": "Card",
    "upi": "UPI",
    "wallet": "Wallet",
    "banktransfer": "Net Banking",
    "netbanking": "Net Banking",
    "onlinebanking": "Net Banking",
}


def _get_connection_target() -> tuple[str, bool]:
    return (MEMORY_DATABASE_URI, True) if USE_MEMORY_DATABASE else (DATABASE_PATH, False)


def _activate_memory_fallback() -> None:
    global USE_MEMORY_DATABASE, MEMORY_KEEPALIVE_CONNECTION

    if USE_MEMORY_DATABASE and MEMORY_KEEPALIVE_CONNECTION is not None:
        return

    USE_MEMORY_DATABASE = True
    MEMORY_KEEPALIVE_CONNECTION = sqlite3.connect(MEMORY_DATABASE_URI, uri=True, check_same_thread=False)
    MEMORY_KEEPALIVE_CONNECTION.row_factory = sqlite3.Row
    MEMORY_KEEPALIVE_CONNECTION.execute("PRAGMA foreign_keys = ON")


def get_connection() -> sqlite3.Connection:
    target, use_uri = _get_connection_target()
    try:
        connection = sqlite3.connect(target, uri=use_uri, check_same_thread=False)
    except Exception:
        _activate_memory_fallback()
        connection = sqlite3.connect(MEMORY_DATABASE_URI, uri=True, check_same_thread=False)

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db() -> None:
    schema = """
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS user_settings (
        user_id INTEGER PRIMARY KEY,
        monthly_budget REAL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS expenses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        date TEXT NOT NULL,
        category TEXT NOT NULL,
        amount REAL NOT NULL CHECK(amount >= 0),
        payment_mode TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
    );

    CREATE INDEX IF NOT EXISTS idx_expenses_user_date ON expenses(user_id, date DESC, id DESC);
    """

    with get_connection() as connection:
        connection.executescript(schema)


def get_expense_count() -> int:
    try:
        with get_connection() as connection:
            row = connection.execute("SELECT COUNT(*) AS count FROM expenses").fetchone()
            return int(row["count"]) if row else 0
    except Exception:
        return 0


def ensure_demo_user() -> int | None:
    password_hash = generate_password_hash(SAMPLE_PASSWORD)

    existing_user = get_user_by_username(SAMPLE_USERNAME)
    if existing_user:
        try:
            with get_connection() as connection:
                connection.execute(
                    "UPDATE users SET password_hash = ? WHERE id = ?",
                    (password_hash, existing_user["id"]),
                )
            return int(existing_user["id"])
        except Exception:
            return None

    legacy_user = get_user_by_username(LEGACY_SAMPLE_USERNAME)
    if legacy_user:
        try:
            with get_connection() as connection:
                connection.execute(
                    "UPDATE users SET username = ?, password_hash = ? WHERE id = ?",
                    (SAMPLE_USERNAME, password_hash, legacy_user["id"]),
                )
            return int(legacy_user["id"])
        except Exception:
            return None

    try:
        with get_connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO users (username, password_hash, created_at)
                VALUES (?, ?, ?)
                """,
                (SAMPLE_USERNAME, password_hash, _now()),
            )
            return int(cursor.lastrowid)
    except Exception:
        return None


def clear_demo_expenses(user_id: int) -> None:
    try:
        with get_connection() as connection:
            connection.execute("DELETE FROM expenses WHERE user_id = ?", (user_id,))
    except Exception:
        return


def import_sample_records(user_id: int, records: list[dict[str, Any]]) -> int:
    if not records:
        return 0

    now = _now()

    try:
        with get_connection() as connection:
            existing_rows = connection.execute(
                """
                SELECT date, category, amount, payment_mode
                FROM expenses
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchall()

            existing_counts = Counter(
                _make_expense_key(
                    row["date"],
                    row["category"],
                    row["amount"],
                    row["payment_mode"],
                )
                for row in existing_rows
            )

            rows_to_insert: list[tuple[int, str, str, float, str, str, str]] = []
            for record in records:
                key = _make_expense_key(
                    record["date"],
                    record["category"],
                    record["amount"],
                    record.get("payment_mode", "Cash"),
                )
                if existing_counts[key] > 0:
                    existing_counts[key] -= 1
                    continue

                rows_to_insert.append(
                    (
                        user_id,
                        key[0],
                        key[1],
                        key[2],
                        key[3],
                        now,
                        now,
                    )
                )

            if not rows_to_insert:
                return 0

            connection.executemany(
                """
                INSERT INTO expenses (user_id, date, category, amount, payment_mode, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            return len(rows_to_insert)
    except Exception:
        return 0


def load_demo_dataset_records() -> tuple[list[dict[str, Any]], list[str]]:
    messages: list[str] = []
    frames: list[pd.DataFrame] = []

    for dataset_path in DATASET_PATHS:
        frame, frame_messages = _load_and_standardize_dataset(dataset_path)
        messages.extend(frame_messages)
        if not frame.empty:
            frames.append(frame)

    if not frames:
        messages.append(f"No valid dataset rows were available for {SAMPLE_USERNAME}.")
        return [], messages

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("date").reset_index(drop=True)
    records = [
        {
            "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
            "category": str(row["category"]),
            "amount": round(float(row["amount"]), 2),
            "payment_mode": normalize_payment_mode_value(row["payment_mode"]),
        }
        for _, row in combined.iterrows()
    ]

    messages.append(f"Prepared {len(records)} cleaned expense row(s) for {SAMPLE_USERNAME}.")
    return records, messages


def bootstrap_database(_sample_csv_path: str | None = None) -> list[str]:
    messages: list[str] = []

    try:
        init_db()
    except Exception:
        messages.append("Database file unavailable. Using safe in-memory mode.")
        _activate_memory_fallback()
        init_db()

    demo_user_id = ensure_demo_user()
    if demo_user_id is None:
        messages.append("Sample login could not be prepared safely.")
        return messages

    dataset_records, dataset_messages = load_demo_dataset_records()
    messages.extend(dataset_messages)

    inserted_count = import_sample_records(demo_user_id, dataset_records)
    if dataset_records:
        if inserted_count > 0:
            messages.append(f"Inserted {inserted_count} dataset expense row(s) for {SAMPLE_USERNAME}.")
        else:
            messages.append(f"No new dataset rows were needed for {SAMPLE_USERNAME}.")

    messages.append(f"Sample login available: username {SAMPLE_USERNAME}, password {SAMPLE_PASSWORD}")
    return messages


def create_user(username: str, password_hash: str) -> tuple[bool, str]:
    try:
        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO users (username, password_hash, created_at)
                VALUES (?, ?, ?)
                """,
                (username, password_hash, _now()),
            )
        return True, "Account created successfully."
    except sqlite3.IntegrityError:
        return False, "That username is already taken."
    except Exception:
        return False, "Account could not be created right now. Please try again."


def get_user_by_username(username: str) -> dict[str, Any] | None:
    try:
        with get_connection() as connection:
            row = connection.execute(
                "SELECT id, username, password_hash, created_at FROM users WHERE username = ?",
                (username,),
            ).fetchone()
            return dict(row) if row else None
    except Exception:
        return None


def get_user_by_id(user_id: int) -> dict[str, Any] | None:
    try:
        with get_connection() as connection:
            row = connection.execute(
                "SELECT id, username, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            return dict(row) if row else None
    except Exception:
        return None


def get_user_settings(user_id: int) -> dict[str, Any]:
    default_settings = {"monthly_budget": None}

    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                SELECT monthly_budget
                FROM user_settings
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()
            if not row:
                return default_settings

            monthly_budget = row["monthly_budget"]
            return {
                "monthly_budget": round(float(monthly_budget), 2) if monthly_budget is not None else None,
            }
    except Exception:
        return default_settings


def set_monthly_budget(user_id: int, monthly_budget: float) -> tuple[bool, str]:
    try:
        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO user_settings (user_id, monthly_budget, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    monthly_budget = excluded.monthly_budget,
                    updated_at = excluded.updated_at
                """,
                (user_id, monthly_budget, _now()),
            )
        return True, "Monthly budget updated successfully."
    except Exception:
        return False, "Monthly budget could not be updated right now."


def create_expense(user_id: int, payload: dict[str, Any]) -> tuple[bool, str]:
    try:
        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO expenses (user_id, date, category, amount, payment_mode, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    payload["date"],
                    payload["category"],
                    float(payload["amount"]),
                    payload["payment_mode"],
                    _now(),
                    _now(),
                ),
            )
        return True, "Transaction added successfully."
    except Exception:
        return False, "Transaction could not be added right now."


def update_expense(expense_id: int, user_id: int, payload: dict[str, Any]) -> tuple[bool, str]:
    try:
        with get_connection() as connection:
            cursor = connection.execute(
                """
                UPDATE expenses
                SET date = ?, category = ?, amount = ?, payment_mode = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (
                    payload["date"],
                    payload["category"],
                    float(payload["amount"]),
                    payload["payment_mode"],
                    _now(),
                    expense_id,
                    user_id,
                ),
            )
            if cursor.rowcount == 0:
                return False, "Transaction not found."
        return True, "Transaction updated successfully."
    except Exception:
        return False, "Transaction could not be updated right now."


def delete_expense(expense_id: int, user_id: int) -> tuple[bool, str]:
    try:
        with get_connection() as connection:
            cursor = connection.execute(
                "DELETE FROM expenses WHERE id = ? AND user_id = ?",
                (expense_id, user_id),
            )
            if cursor.rowcount == 0:
                return False, "Transaction not found."
        return True, "Transaction deleted successfully."
    except Exception:
        return False, "Transaction could not be deleted right now."


def get_expense_by_id(expense_id: int, user_id: int) -> dict[str, Any] | None:
    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                SELECT id, user_id, date, category, amount, payment_mode, created_at, updated_at
                FROM expenses
                WHERE id = ? AND user_id = ?
                """,
                (expense_id, user_id),
            ).fetchone()
            if not row:
                return None
            return serialize_expense(dict(row))
    except Exception:
        return None


def get_expenses_for_user(user_id: int) -> list[dict[str, Any]]:
    try:
        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT id, user_id, date, category, amount, payment_mode, created_at, updated_at
                FROM expenses
                WHERE user_id = ?
                ORDER BY date DESC, id DESC
                """,
                (user_id,),
            ).fetchall()
            return [serialize_expense(dict(row)) for row in rows]
    except Exception:
        return []


def normalize_column_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def detect_column(columns: list[str], aliases: list[str], keywords: list[str] | None = None) -> str | None:
    normalized_lookup = {normalize_column_name(column): column for column in columns}

    for alias in aliases:
        normalized_alias = normalize_column_name(alias)
        if normalized_alias in normalized_lookup:
            return normalized_lookup[normalized_alias]

    if keywords:
        for column in columns:
            normalized_column = normalize_column_name(column)
            if any(keyword in normalized_column for keyword in keywords):
                return column

    return None


def normalize_category_value(value: Any) -> str:
    if value is None or pd.isna(value):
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


def normalize_payment_mode_value(value: Any) -> str:
    if value is None or pd.isna(value):
        return "Cash"

    cleaned = re.sub(r"[^a-z]", "", str(value).strip().lower())
    if not cleaned:
        return "Cash"

    return PAYMENT_MODE_ALIASES.get(cleaned, "Cash")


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
            "": pd.NA,
            "nan": pd.NA,
            "NaN": pd.NA,
            "None": pd.NA,
            "none": pd.NA,
            "null": pd.NA,
            "N/A": pd.NA,
            "n/a": pd.NA,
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
    cleaned = cleaned.str.replace("Ã¢â€šÂ¹", "", regex=False)
    cleaned = cleaned.str.replace("â‚¹", "", regex=False)
    cleaned = cleaned.str.replace(r"(?i)\brs\.?\b", "", regex=True)
    cleaned = cleaned.str.replace(",", "", regex=False)
    cleaned = cleaned.str.replace(r"[^\d\.\-]", "", regex=True)
    cleaned = cleaned.replace({"": pd.NA, "-": pd.NA, ".": pd.NA, "-.": pd.NA})
    return pd.to_numeric(cleaned, errors="coerce")


def filter_outliers(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or len(frame) < 8:
        return frame

    q1 = frame["amount"].quantile(0.25)
    q3 = frame["amount"].quantile(0.75)
    iqr = q3 - q1
    if iqr <= 0:
        return frame

    upper_bound = q3 + (1.5 * iqr)
    filtered = frame[frame["amount"] <= upper_bound].copy()
    return filtered if not filtered.empty else frame


def _load_and_standardize_dataset(dataset_path: str) -> tuple[pd.DataFrame, list[str]]:
    messages: list[str] = []
    dataset_name = os.path.basename(dataset_path)

    if not os.path.exists(dataset_path):
        messages.append(f"Dataset missing: {dataset_name}. Skipped safely.")
        return pd.DataFrame(columns=["date", "category", "amount", "payment_mode"]), messages

    try:
        data_frame = pd.read_csv(dataset_path, low_memory=False)
    except Exception as error:
        messages.append(f"Dataset {dataset_name} could not be read safely: {error}")
        return pd.DataFrame(columns=["date", "category", "amount", "payment_mode"]), messages

    original_columns = list(data_frame.columns)
    date_column = detect_column(
        original_columns,
        aliases=["date", "transaction_date", "expense_date", "payment_date", "record_date"],
        keywords=["date"],
    )
    amount_column = detect_column(
        original_columns,
        aliases=["amount", "transaction_amount", "expense_amount", "total_amount", "value"],
        keywords=["amount", "value", "total"],
    )
    transaction_type_column = detect_column(
        original_columns,
        aliases=["transaction_type", "type", "entry_type", "record_type"],
        keywords=["type"],
    )
    category_column = detect_column(
        original_columns,
        aliases=["category", "expense_category", "transaction_category"],
        keywords=["category"],
    )
    payment_mode_column = detect_column(
        original_columns,
        aliases=["payment_mode", "payment_method", "mode", "payment_type"],
        keywords=["payment", "mode"],
    )

    if date_column is None or amount_column is None:
        messages.append(f"Dataset {dataset_name} is missing a usable date/amount column. Skipped safely.")
        return pd.DataFrame(columns=["date", "category", "amount", "payment_mode"]), messages

    working = data_frame[[date_column, amount_column]].copy()
    working.columns = ["date", "amount"]
    if transaction_type_column:
        working["transaction_type"] = data_frame[transaction_type_column]
    if category_column:
        working["category"] = data_frame[category_column]
    else:
        working["category"] = "Other"
    if payment_mode_column:
        working["payment_mode"] = data_frame[payment_mode_column]
    else:
        working["payment_mode"] = "Cash"

    working["date"] = parse_mixed_dates(working["date"])
    working["amount"] = parse_amounts(working["amount"])
    working["category"] = working["category"].apply(normalize_category_value)
    working["payment_mode"] = working["payment_mode"].apply(normalize_payment_mode_value)

    if "transaction_type" in working.columns:
        transaction_types = working["transaction_type"].astype(str).str.strip().str.lower()
        expense_mask = transaction_types.str.contains("expense", na=False)
        if expense_mask.any():
            working = working.loc[expense_mask].copy()
        else:
            working = working.loc[~working["category"].str.lower().isin(INCOME_TERMS)].copy()
    else:
        working = working.loc[~working["category"].str.lower().isin(INCOME_TERMS)].copy()

    initial_count = len(working)
    working = working.dropna(subset=["date", "amount"])
    working = working[working["amount"] > 0].copy()
    working = filter_outliers(working)
    dropped_count = max(initial_count - len(working), 0)
    messages.append(
        f"Dataset {dataset_name}: kept {len(working)} cleaned expense row(s); dropped {dropped_count} invalid/outlier row(s)."
    )

    return working[["date", "category", "amount", "payment_mode"]], messages


def _make_expense_key(date_value: Any, category: Any, amount: Any, payment_mode: Any) -> tuple[str, str, float, str]:
    return (
        str(date_value).strip(),
        normalize_category_value(category),
        round(float(amount), 2),
        normalize_payment_mode_value(payment_mode),
    )


def _now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds")
