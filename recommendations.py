"""Simple, explainable savings suggestions based on household usage."""

from __future__ import annotations

import pandas as pd


def make_recommendations(usage: pd.DataFrame, forecast: pd.DataFrame) -> list[str]:
    recent = usage.tail(min(30, len(usage)))
    baseline = float(recent["kwh"].mean())
    weekend = recent.loc[pd.to_datetime(recent["date"]).dt.dayofweek >= 5, "kwh"].mean()
    weekday = recent.loc[pd.to_datetime(recent["date"]).dt.dayofweek < 5, "kwh"].mean()
    tips = []
    if not pd.isna(weekend) and not pd.isna(weekday) and weekend > weekday * 1.12:
        tips.append("Weekend usage is noticeably higher. Review long-running appliances such as water heaters, dryers, and air conditioners on those days.")
    if len(recent) >= 14 and recent["kwh"].tail(7).mean() > recent["kwh"].head(7).mean() * 1.1:
        tips.append("Your latest week is above the previous week. Check for appliances left on, longer cooling/heating hours, or a change in occupancy.")
    if float(forecast["predicted_kwh"].mean()) > baseline * 1.08:
        tips.append("The forecast is above your recent daily average. Shift flexible loads to off-peak hours if your tariff supports it and avoid running several high-power appliances together.")
    if baseline > 0:
        tips.append("Try switching off standby devices and using LED lighting; compare the next week’s daily average with your current baseline of {:.2f} kWh/day.".format(baseline))
    tips.append("Use fans or natural ventilation when comfortable, and set cooling equipment to a moderate temperature to reduce avoidable consumption.")
    return tips[:4]
