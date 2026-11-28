"""Assessment screening rules; this module never declares food safe."""

def assess_surplus(food_category: str, holding_minutes: int, minutes_since_preparation: int):
    limits = {"Hot meal": 120, "Bakery": 240, "Whole fruit": 480}
    limit = limits.get(food_category)
    checks = {
        "Recognised category": limit is not None,
        "Holding time within configured limit": limit is not None and holding_minutes <= limit,
        "Time since preparation within configured limit": limit is not None and minutes_since_preparation <= limit,
    }
    eligible = all(checks.values())
    return {"eligible": eligible, "checks": checks, "label": "eligible for assessment" if eligible else "not eligible under demo rules",
            "note": "This screening is not a food-safety certification. A responsible staff member must assess and approve."}
