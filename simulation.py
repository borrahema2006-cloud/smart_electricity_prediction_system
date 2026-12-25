"""Software-only appliance switch simulation."""

APPLIANCES = {
    "Lights": 60,
    "Ceiling fan": 75,
    "Television": 120,
    "Refrigerator": 180,
    "Air conditioner": 1500,
    "Washing machine": 500,
}


def appliance_summary(states: dict[str, bool], rate_per_kwh: float) -> tuple[int, int, float]:
    active = [name for name, is_on in states.items() if is_on]
    watts = sum(APPLIANCES[name] for name in active)
    return len(active), watts, watts / 1000 * rate_per_kwh
