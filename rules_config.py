from dataclasses import dataclass

@dataclass
class GeneralRules:
    max_continuous_night: int = 2
    max_nights_per_week: int = 2
    max_continuous_day: int = 3
    max_days_per_week: int = 5
    leave_after_nights: int = 2
    leave_after_days: int = 3
    publish_weeks: int = 6
    rotate_weekends: bool = True
    target_hours_per_week: int = 36  # ✅ added field

# ✅ Corrected default instance
DEFAULT_RULES = GeneralRules()
