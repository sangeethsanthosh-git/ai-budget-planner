from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_PATH = Path("data/data1.csv")
RANDOM_SEED = 42

CATEGORIES = ["Food", "Rent", "Travel", "Shopping", "Utilities", "Health", "Entertainment"]
PAYMENT_MODES = ["Cash", "Card", "UPI"]


def choose_payment_mode(rng: np.random.Generator, category: str) -> str:
    if category == "Rent":
        return rng.choice(PAYMENT_MODES, p=[0.05, 0.25, 0.70])
    if category in {"Shopping", "Travel"}:
        return rng.choice(PAYMENT_MODES, p=[0.10, 0.55, 0.35])
    return rng.choice(PAYMENT_MODES, p=[0.28, 0.22, 0.50])


def bounded_amount(value: float, minimum: float, maximum: float) -> float:
    return round(float(np.clip(value, minimum, maximum)), 2)


def seasonal_multiplier(date: pd.Timestamp) -> float:
    festival_months = {8, 9, 10, 11, 12}
    holiday_months = {4, 5, 12}
    multiplier = 1.0
    if date.month in festival_months:
        multiplier += 0.10
    if date.month in holiday_months:
        multiplier += 0.08
    if date.day <= 5:
        # Spending often rises just after salary is credited.
        multiplier += 0.08
    if date.weekday() >= 5:
        multiplier += 0.12
    return multiplier


def generate_daily_transactions(start: str = "2021-01-01", end: str = "2024-12-31") -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    records: list[dict[str, object]] = []

    months = pd.date_range(start=start, end=end, freq="MS")
    previous_month_total = 88000.0

    for month_index, month_start in enumerate(months):
        month_dates = pd.date_range(month_start, month_start + pd.offsets.MonthEnd(0), freq="D")
        trend = 1.0 + (0.010 * month_index)
        seasonal_wave = 1.0 + 0.045 * np.sin((2 * np.pi * (month_start.month - 1)) / 12)
        festival_bump = 1.10 if month_start.month in {8, 9, 10, 11, 12} else 1.0
        holiday_bump = 1.06 if month_start.month in {4, 5, 12} else 1.0
        target_month_total = previous_month_total * 0.72 + (86000 * trend * seasonal_wave * festival_bump * holiday_bump) * 0.28
        target_month_total += rng.normal(0, 1800)
        target_month_total = float(np.clip(target_month_total, 76000, 145000))
        previous_month_total = target_month_total

        month_records: list[dict[str, object]] = []
        rent_amount = bounded_amount(18500 * trend + rng.normal(0, 250), 17000, 26000)
        month_records.append(
            {
                "date": month_start.replace(day=3).date().isoformat(),
                "amount": rent_amount,
                "category": "Rent",
                "payment_mode": choose_payment_mode(rng, "Rent"),
            }
        )

        for utility_day in (8, 18):
            utility_date = month_start.replace(day=min(utility_day, len(month_dates)))
            amount = bounded_amount(rng.normal(1550, 180) * trend, 950, 3000)
            month_records.append(
                {
                    "date": utility_date.date().isoformat(),
                    "amount": amount,
                    "category": "Utilities",
                    "payment_mode": choose_payment_mode(rng, "Utilities"),
                }
            )

        variable_records: list[dict[str, object]] = []
        for date in month_dates:
            expected_count = 1.75 + (0.45 if date.weekday() >= 5 else 0.0) + (0.25 if date.day <= 5 else 0.0)
            transaction_count = int(np.clip(rng.poisson(expected_count), 1, 5))
            for _ in range(transaction_count):
                category = str(rng.choice(
                    ["Food", "Travel", "Shopping", "Utilities", "Health", "Entertainment"],
                    p=[0.39, 0.07, 0.19, 0.09, 0.08, 0.18],
                ))
                multiplier = seasonal_multiplier(date)
                base_amounts = {
                    "Food": (390, 95, 90, 1100),
                    "Travel": (1150, 360, 250, 3600),
                    "Shopping": (1450, 420, 280, 4600),
                    "Utilities": (760, 160, 220, 2000),
                    "Health": (950, 330, 240, 4200),
                    "Entertainment": (720, 210, 180, 2400),
                }
                mean, std, minimum, maximum = base_amounts[category]
                amount = bounded_amount(rng.normal(mean, std) * multiplier * trend, minimum, maximum)

                if rng.random() < 0.006:
                    category = str(rng.choice(["Health", "Travel", "Shopping"], p=[0.35, 0.30, 0.35]))
                    amount = bounded_amount(amount + rng.uniform(4500, 14500), 5200, 18000)

                variable_records.append(
                    {
                        "date": date.date().isoformat(),
                        "amount": amount,
                        "category": category,
                        "payment_mode": choose_payment_mode(rng, category),
                    }
                )

        fixed_total = sum(float(item["amount"]) for item in month_records)
        variable_total = sum(float(item["amount"]) for item in variable_records)
        scale_factor = max((target_month_total - fixed_total) / variable_total, 0.55)
        for item in variable_records:
            item["amount"] = bounded_amount(float(item["amount"]) * scale_factor, 70, 18000)

        records.extend(month_records)
        records.extend(variable_records)

    frame = pd.DataFrame(records)
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values(["date", "category", "amount"]).reset_index(drop=True)

    monthly_totals = (
        frame.assign(month=frame["date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month", as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "monthly_total"})
    )
    frame["month"] = frame["date"].dt.to_period("M").dt.to_timestamp()
    frame = frame.merge(monthly_totals, on="month", how="left")
    frame = frame.drop(columns=["month"])
    frame["date"] = frame["date"].dt.date.astype(str)
    frame["monthly_total"] = frame["monthly_total"].round(2)
    return frame[["date", "amount", "category", "payment_mode", "monthly_total"]]


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset = generate_daily_transactions()
    dataset.to_csv(OUTPUT_PATH, index=False)

    monthly = dataset[["date", "monthly_total"]].copy()
    monthly["date"] = pd.to_datetime(monthly["date"])
    monthly_summary = monthly.groupby(monthly["date"].dt.to_period("M"))["monthly_total"].first()

    print(f"Saved: {OUTPUT_PATH.resolve()}")
    print(f"Rows: {len(dataset)}")
    print(f"Date range: {dataset['date'].min()} to {dataset['date'].max()}")
    print(f"Monthly points: {len(monthly_summary)}")
    print(f"Monthly total min/max: {monthly_summary.min():.2f} / {monthly_summary.max():.2f}")
    print("Category counts:")
    print(dataset["category"].value_counts().to_string())


if __name__ == "__main__":
    main()
