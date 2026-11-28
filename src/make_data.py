"""Create a clearly labelled, deterministic synthetic college-mess dataset."""
from pathlib import Path
import numpy as np
import pandas as pd


def make_data(days: int = 365, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    rows = []
    for i, date in enumerate(dates):
        dow = date.dayofweek
        weekend = dow >= 5
        holiday = (date.month == 1 and date.day == 26) or (date.month == 8 and date.day == 15)
        exam = (date.month in (4, 5, 11, 12) and 10 <= date.day <= 22)
        temperature = 25 + 8 * np.sin((date.dayofyear - 80) * 2 * np.pi / 365) + rng.normal(0, 2)
        rainfall = max(0, rng.gamma(1.3, 3) - 2) if date.month in (6, 7, 8, 9) else max(0, rng.normal(0.4, 1))
        for meal in ("Breakfast", "Lunch", "Dinner"):
            base = {"Breakfast": 320, "Lunch": 540, "Dinner": 470}[meal]
            menu = rng.choice(["North Indian", "South Indian", "Continental"])
            menu_effect = {"North Indian": 8, "South Indian": 3, "Continental": 16}[menu]
            demand = base - (70 if weekend else 0) - (65 if holiday else 0) - (35 if exam else 0)
            demand += menu_effect + 0.7 * (temperature - 25) - 1.3 * rainfall + 14 * np.sin(2 * np.pi * i / 7)
            demand = max(80, int(round(demand + rng.normal(0, 28))))
            prepared = max(0, int(round(demand * rng.normal(1.08, 0.045))))
            consumed = min(demand, prepared)
            rows.append({
                "date": date, "meal_period": meal,
                "menu_category": menu,
                "expected_attendance": int(round(demand * rng.normal(1.01, 0.03))),
                "demand": demand, "prepared_qty": prepared, "consumed_qty": consumed,
                "served_qty": consumed, "leftover_qty": max(0, prepared - consumed),
                "discarded_qty": max(0, prepared - consumed), "is_weekend": int(weekend),
                "is_holiday": int(holiday), "is_exam_day": int(exam),
                "temperature": round(float(temperature), 1), "rainfall": round(float(rainfall), 1),
                "data_label": "SYNTHETIC",
            })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "meal_period"]).reset_index(drop=True)
    grp = df.groupby("meal_period")["demand"]
    df["previous_day_demand"] = grp.shift(1)
    df["rolling_7d_demand"] = grp.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    # First observation has no history; use only earlier observations available.
    df["previous_day_demand"] = df["previous_day_demand"].fillna(df["demand"].iloc[0])
    df["rolling_7d_demand"] = df["rolling_7d_demand"].fillna(df["previous_day_demand"])
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "synthetic_mess_data.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    make_data().to_csv(out, index=False)
    print(f"Wrote labelled synthetic dataset: {out}")
