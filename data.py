"""Data loading and demo-data helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_demo_data(days: int = 365, seed: int = 7) -> pd.DataFrame:
    """Create a reproducible daily household usage history for first-run demos."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize() - pd.Timedelta(days=1), periods=days, freq="D")
    day = np.arange(days)
    weekly = np.where(dates.dayofweek >= 5, 0.65, 0.0)
    seasonal = 1.3 * np.sin(2 * np.pi * (day / 365.0 - 0.15))
    trend = day * 0.001
    kwh = 10.5 + weekly + seasonal + trend + rng.normal(0, 0.9, days)
    return pd.DataFrame({"date": dates, "kwh": np.clip(kwh, 3.0, None).round(2)})


def normalize_upload(frame: pd.DataFrame) -> pd.DataFrame:
    """Map common date/usage headers to date and daily kWh records."""
    if frame.empty:
        raise ValueError("The CSV has no rows.")
    normalized = {str(col).strip().lower().replace(" ", "_"): col for col in frame.columns}
    date_col = next((normalized[key] for key in normalized if any(token in key for token in ("date", "time", "datetime", "timestamp"))), None)
    usage_col = next((normalized[key] for key in normalized if any(token in key for token in ("kwh", "consumption", "energy", "usage", "power")) and key != str(date_col).lower()), None)
    if date_col is None or usage_col is None:
        raise ValueError("Could not identify date/time and consumption columns. Rename them to Date and kWh (or Consumption).")
    result = pd.DataFrame({"date": pd.to_datetime(frame[date_col], errors="coerce"), "kwh": pd.to_numeric(frame[usage_col], errors="coerce")})
    result = result.dropna(subset=["date", "kwh"])
    if result.empty:
        raise ValueError("No valid date and numeric consumption rows were found.")
    if (result["kwh"] < 0).any():
        raise ValueError("Consumption values must be zero or greater.")
    result["date"] = result["date"].dt.normalize()
    result = result.groupby("date", as_index=False)["kwh"].sum().sort_values("date").reset_index(drop=True)
    if len(result) < 21:
        raise ValueError("At least 21 daily records are needed. Hourly records are accepted and summed by date.")
    return result
