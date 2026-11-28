"""Dataset loading, validation and derived features for the dashboard."""
from pathlib import Path
import pandas as pd
from src.make_data import make_data

REQUIRED_COLUMNS = [
    "date", "meal_period", "menu_category", "expected_attendance", "demand",
    "prepared_qty", "consumed_qty", "leftover_qty", "is_weekend", "is_holiday",
    "is_exam_day", "temperature", "rainfall",
]
NUMERIC_COLUMNS = ["expected_attendance", "demand", "prepared_qty", "consumed_qty",
                   "leftover_qty", "is_weekend", "is_holiday", "is_exam_day",
                   "temperature", "rainfall"]


def load_demo_dataset(path: Path) -> pd.DataFrame:
    if path.exists():
        return validate_dataset(pd.read_csv(path))
    frame = make_data()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return validate_dataset(frame)


def validate_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize and validate a demo or user-supplied CSV without changing source rows."""
    data = frame.copy()
    if data.empty:
        raise ValueError("The dataset has no service rows.")
    missing = [name for name in REQUIRED_COLUMNS if name not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    if data["date"].isna().any():
        raise ValueError("The date column contains blank or unrecognized dates.")
    data["meal_period"] = data["meal_period"].astype(str).str.strip().str.title()
    if data["meal_period"].eq("").any():
        raise ValueError("Meal period cannot be blank.")
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if data[column].isna().any():
            raise ValueError(f"Column '{column}' contains blank or non-numeric values.")
    quantity_cols = ["expected_attendance", "demand", "prepared_qty", "consumed_qty", "leftover_qty"]
    if (data[quantity_cols] < 0).any().any():
        raise ValueError("Attendance, demand and food quantities must be non-negative.")
    if (data["consumed_qty"] > data["prepared_qty"]).any():
        raise ValueError("Consumed quantity cannot exceed prepared quantity.")
    if (data["leftover_qty"] != data["prepared_qty"] - data["consumed_qty"]).any():
        raise ValueError("Each row must satisfy leftover_qty = prepared_qty - consumed_qty.")
    data["menu_category"] = data["menu_category"].fillna("Unspecified").astype(str)
    data["data_label"] = data.get("data_label", "UPLOADED — SOURCE NOT VERIFIED")
    data = data.sort_values(["date", "meal_period"]).reset_index(drop=True)
    data["dow"] = data["date"].dt.dayofweek
    grouped = data.groupby("meal_period")["demand"]
    data["previous_day_demand"] = grouped.shift(1)
    data["rolling_7d_demand"] = grouped.transform(lambda values: values.shift(1).rolling(7, min_periods=1).mean())
    first = data.groupby("meal_period")["demand"].transform("first")
    data["previous_day_demand"] = data["previous_day_demand"].fillna(first)
    data["rolling_7d_demand"] = data["rolling_7d_demand"].fillna(data["previous_day_demand"])
    return data


def dataset_quality(frame: pd.DataFrame) -> dict:
    duplicate_services = int(frame.duplicated(["date", "meal_period"]).sum())
    return {
        "rows": len(frame),
        "start": frame["date"].min().date(),
        "end": frame["date"].max().date(),
        "meal_periods": int(frame["meal_period"].nunique()),
        "missing_cells": int(frame[REQUIRED_COLUMNS].isna().sum().sum()),
        "duplicate_services": duplicate_services,
        "total_prepared": int(frame["prepared_qty"].sum()),
        "total_consumed": int(frame["consumed_qty"].sum()),
        "total_leftover": int(frame["leftover_qty"].sum()),
    }


def load_recipient_scenario(path: Path) -> pd.DataFrame:
    """Load and validate the separate, explicitly simulated recipient scenario."""
    recipients = pd.read_csv(path)
    required = ["recipient_name", "need", "capacity", "distance_km"]
    missing = [name for name in required if name not in recipients.columns]
    if missing:
        raise ValueError("Recipient scenario is missing: " + ", ".join(missing))
    if recipients[required].isna().any().any():
        raise ValueError("Recipient scenario has blank required values.")
    for column in ["need", "capacity", "distance_km"]:
        recipients[column] = pd.to_numeric(recipients[column], errors="raise")
    if (recipients[["need", "capacity", "distance_km"]] < 0).any().any():
        raise ValueError("Recipient needs, capacities and distances must be non-negative.")
    return recipients
