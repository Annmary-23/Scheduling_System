import pandas as pd
from ortools.sat.python import cp_model
from datetime import datetime, timedelta


# --------------------------------------------
# RULES CLASS
# --------------------------------------------
class Rules:
    def __init__(
        self,
        publish_weeks=1,              # ✅ Only 1 week
        max_continuous_day=5,
        max_continuous_night=3,
        leave_after_nights=2,
        leave_after_days=0,
        target_hours_per_week=36      # ✅ Expected total working hours
    ):
        self.publish_weeks = publish_weeks
        self.max_continuous_day = max_continuous_day
        self.max_continuous_night = max_continuous_night
        self.leave_after_nights = leave_after_nights
        self.leave_after_days = leave_after_days
        self.target_hours_per_week = target_hours_per_week


# --------------------------------------------
# MAIN SCHEDULER FUNCTION
# --------------------------------------------
def generate_schedule(staff_csv, holidays_csv, rules: Rules):
    staff = pd.read_csv(staff_csv)
    holidays = pd.read_csv(holidays_csv)

    # ✅ Generate only one week
    days = 7
    shifts = ["Morning", "Day", "Evening", "Night", "Off"]

    shift_hours = {
        "Morning": 6,   # 08:00–14:00
        "Day": 12,      # 08:00–20:00
        "Evening": 5,   # 17:00–22:00
        "Night": 12,    # 20:00–08:00
        "Off": 0,
    }

    # --------------------------------------------
    # MODEL CREATION
    # --------------------------------------------
    model = cp_model.CpModel()
    schedule = {}

    for _, row in staff.iterrows():
        name = row["name"]
        schedule[name] = {}
        for d in range(days):
            schedule[name][d] = {s: model.NewBoolVar(f"{name}_{d}_{s}") for s in shifts}

    # --------------------------------------------
    # INDIVIDUAL STAFF CONSTRAINTS
    # --------------------------------------------
    for _, row in staff.iterrows():
        name = row["name"]
        night_only = str(row.get("night_only", "No")).lower() == "yes"
        new_staff = str(row.get("new_staff", "No")).lower() == "yes"

        for d in range(days):
            # Exactly one shift per day
            model.Add(sum(schedule[name][d][s] for s in shifts) == 1)

            # Night-only restriction
            if night_only:
                for s in ["Morning", "Day", "Evening"]:
                    model.Add(schedule[name][d][s] == 0)

        # No night immediately after day
        for d in range(days - 1):
            model.Add(schedule[name][d]["Day"] + schedule[name][d + 1]["Night"] <= 1)

        # Max continuous nights
        for d in range(days - rules.max_continuous_night):
            model.Add(
                sum(schedule[name][d + i]["Night"] for i in range(rules.max_continuous_night + 1))
                <= rules.max_continuous_night
            )

        # Max continuous days
        for d in range(days - rules.max_continuous_day):
            model.Add(
                sum(schedule[name][d + i]["Day"] for i in range(rules.max_continuous_day + 1))
                <= rules.max_continuous_day
            )

        # 🚫 No two consecutive Off days
        for d in range(days - 1):
            model.Add(schedule[name][d]["Off"] + schedule[name][d + 1]["Off"] <= 1)

        # ✅ At least two Off days per week
        model.Add(sum(schedule[name][d]["Off"] for d in range(days)) >= 2)

    # --------------------------------------------
    # COVERAGE CONSTRAINTS
    # --------------------------------------------
    for d in range(days):
        model.Add(sum(schedule[name][d]["Day"] for name in staff["name"]) >= 2)
        model.Add(sum(schedule[name][d]["Night"] for name in staff["name"]) >= 2)
        model.Add(sum(schedule[name][d]["Morning"] for name in staff["name"]) >= 1)
        model.Add(sum(schedule[name][d]["Evening"] for name in staff["name"]) >= 1)

    # --------------------------------------------
    # NEW STAFF SEPARATION RULE
    # --------------------------------------------
    new_staff_names = [
        n for n, v in zip(staff["name"], staff.get("new_staff", ["No"])) if str(v).lower() == "yes"
    ]
    if len(new_staff_names) >= 2:
        for d in range(days):
            for s in ["Day", "Night", "Morning", "Evening"]:
                model.Add(sum(schedule[n][d][s] for n in new_staff_names) <= 1)

    # --------------------------------------------
    # FAIRNESS & HOUR BALANCING
    # --------------------------------------------
    total_hours = {
        name: sum(schedule[name][d][s] * shift_hours[s] for d in range(days) for s in shifts)
        for name in staff["name"]
    }

    deviation_terms = []
    names = list(staff["name"])

    for name in names:
        deviation = model.NewIntVar(-200, 200, f"deviation_{name}")
        target = rules.target_hours_per_week
        model.Add(deviation == total_hours[name] - target)
        abs_dev = model.NewIntVar(0, 200, f"abs_dev_{name}")
        model.AddAbsEquality(abs_dev, deviation)
        deviation_terms.append(abs_dev)

        # ✅ Off-days logic for high-hour staff
        off_days = sum(schedule[name][d]["Off"] for d in range(days))
        model.Add(off_days >= 2)

        # Determine if someone exceeds target hours
        high_work = model.NewBoolVar(f"{name}_highwork")
        model.Add(total_hours[name] > target).OnlyEnforceIf(high_work)
        model.Add(total_hours[name] <= target).OnlyEnforceIf(high_work.Not())

        # Penalty for not getting 3 offs if high-work
        missing_off_penalty = model.NewIntVar(0, 3, f"{name}_missing_off")
        model.Add(missing_off_penalty == 3 - off_days)
        weighted_penalty = model.NewIntVar(0, 3, f"{name}_weighted_penalty")

        # If high_work=1 → penalty applies, else 0
        model.Add(weighted_penalty == missing_off_penalty).OnlyEnforceIf(high_work)
        model.Add(weighted_penalty == 0).OnlyEnforceIf(high_work.Not())
        deviation_terms.append(weighted_penalty)

    # ✅ Fairness between staff (pairwise)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            diff = model.NewIntVar(-200, 200, f"diff_{names[i]}_{names[j]}")
            model.Add(diff == total_hours[names[i]] - total_hours[names[j]])
            abs_diff = model.NewIntVar(0, 200, f"absdiff_{names[i]}_{names[j]}")
            model.AddAbsEquality(abs_diff, diff)
            deviation_terms.append(abs_diff)

    # Objective: minimize total deviation
    model.Minimize(sum(deviation_terms))

    # --------------------------------------------
    # SOLVE
    # --------------------------------------------
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 30
    solver.parameters.num_search_workers = 8
    solver.Solve(model)

    # --------------------------------------------
    # BUILD RESULT
    # --------------------------------------------
    start_date = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)
    result = []

    for _, row in staff.iterrows():
        name = row["name"]
        for d in range(days):
            shift = next(s for s in shifts if solver.Value(schedule[name][d][s]) == 1)
            date = (start_date + timedelta(days=d)).strftime("%Y-%m-%d")
            result.append({"name": name, "date": date, "shift": shift})

    df = pd.DataFrame(result)
    output_path = "generated_rota.csv"
    df.to_csv(output_path, index=False)
    return output_path


# --------------------------------------------
# MAIN TEST (manual run)
# --------------------------------------------
if __name__ == "__main__":
    DEFAULT_RULES = Rules(publish_weeks=1)
    output = generate_schedule("data/staff_list.csv", "data/holidays_list.csv", DEFAULT_RULES)
    print(f"✅ Weekly schedule saved to: {output}")
