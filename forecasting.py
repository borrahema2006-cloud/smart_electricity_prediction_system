"""Daily time-series features and short-horizon forecasting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


@dataclass
class ForecastResult:
    forecast: pd.DataFrame
    model_name: str
    mae: float | None


def _features(history: list[float], when: pd.Timestamp) -> list[float]:
    vals = np.asarray(history, dtype=float)
    def lag(n: int) -> float:
        return float(vals[-n]) if len(vals) >= n else float(vals[0])
    return [
        when.dayofweek, when.dayofyear, when.month,
        lag(1), lag(2), lag(7), lag(14),
        float(vals[-7:].mean()), float(vals[-min(30, len(vals)):].mean()),
    ]


def _training_rows(data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    values = data["kwh"].astype(float).tolist()
    dates = pd.to_datetime(data["date"]).tolist()
    x, y = [], []
    for i in range(14, len(values)):
        x.append(_features(values[:i], pd.Timestamp(dates[i])))
        y.append(values[i])
    return np.asarray(x), np.asarray(y)


def _model(name: str):
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=180, min_samples_leaf=2, random_state=42, n_jobs=-1)
    return LinearRegression()


def forecast_consumption(data: pd.DataFrame, horizon: int = 14, model_name: str = "Random Forest") -> ForecastResult:
    if len(data) < 21:
        raise ValueError("At least 21 daily records are needed to create a useful forecast.")
    ordered = data.sort_values("date").reset_index(drop=True)
    x, y = _training_rows(ordered)
    split = max(1, int(len(y) * 0.8))
    score_model = _model(model_name)
    score_model.fit(x[:split], y[:split])
    mae = float(mean_absolute_error(y[split:], score_model.predict(x[split:]))) if split < len(y) else None
    final_model = _model(model_name)
    final_model.fit(x, y)
    history = ordered["kwh"].astype(float).tolist()
    last_date = pd.Timestamp(ordered["date"].iloc[-1])
    rows = []
    for offset in range(1, horizon + 1):
        next_date = last_date + pd.Timedelta(days=offset)
        prediction = max(0.0, float(final_model.predict([_features(history, next_date)])[0]))
        rows.append({"date": next_date, "predicted_kwh": round(prediction, 2)})
        history.append(prediction)
    return ForecastResult(pd.DataFrame(rows), model_name, mae)
