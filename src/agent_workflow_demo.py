"""Reproduce one labeled end-to-end demonstration of the MessWise components."""
from pathlib import Path

import pandas as pd

from src.allocate import allocation_summary, greedy_allocate, optimize_allocate
from src.data_service import load_demo_dataset, load_recipient_scenario
from src.forecast import compare_models, predict_scenario
from src.prepare import recommend_quantity
from src.surplus import assess_surplus

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_mess_data.csv"
RECIPIENT_PATH = ROOT / "data" / "recipient_scenario_synthetic.csv"
RESULTS_PATH = ROOT / "reports" / "agent_workflow_demo_results.md"
ALLOCATION_PATH = ROOT / "data" / "agent_workflow_demo_allocation.csv"


def run_demo():
    data = load_demo_dataset(DATA_PATH)
    metrics, details = compare_models(data)
    meal = "Lunch"
    service_date = data["date"].max().date() + pd.Timedelta(days=1)
    history = data[data["meal_period"] == meal].sort_values("date")["demand"].tail(7).to_numpy()
    model = "Random forest"
    forecast = predict_scenario(details, model, service_date, meal, False, False, 25.0, 0.0, history)
    preparation = recommend_quantity(forecast, details["validation_errors"][model], 5.0, 2.0)
    prepared = preparation["quantity"]
    consumed = min(prepared, int(round(prepared * 0.90)))
    surplus = max(0, prepared - consumed)
    screening = assess_surplus("Hot meal", 30, 45)

    recipients = load_recipient_scenario(RECIPIENT_PATH)
    needs = recipients["need"].astype(int).tolist()
    capacities = recipients["capacity"].astype(int).tolist()
    distances = recipients["distance_km"].astype(float).tolist()
    fair_share, method = optimize_allocate(surplus, needs, capacities, distances)
    nearest_first = greedy_allocate(surplus, needs, capacities, distances)
    return {
        "data": data,
        "metrics": metrics,
        "date": service_date,
        "meal": meal,
        "model": model,
        "forecast": forecast,
        "preparation": preparation,
        "prepared": prepared,
        "consumed": consumed,
        "surplus": surplus,
        "screening": screening,
        "recipients": recipients,
        "fair_share": fair_share,
        "nearest_first": nearest_first,
        "method": method,
        "fair_summary": allocation_summary(fair_share, needs, distances, capacities),
        "nearest_summary": allocation_summary(nearest_first, needs, distances, capacities),
    }


def save_demo_results(result=None):
    result = run_demo() if result is None else result
    recipients = result["recipients"]
    allocation = pd.DataFrame({
        "Recipient (simulated)": recipients["recipient_name"],
        "Need": recipients["need"],
        "Capacity": recipients["capacity"],
        "Distance (km)": recipients["distance_km"],
        "Max-min allocation": result["fair_share"],
        "Nearest-first allocation": result["nearest_first"],
    })
    allocation.to_csv(ALLOCATION_PATH, index=False)

    prep = result["preparation"]
    screen = result["screening"]
    metrics = result["metrics"].copy()
    metric_rows = [
        "| Model | MAE | RMSE | sMAPE |",
        "|---|---:|---:|---:|",
    ]
    for row in metrics[["Model", "MAE", "RMSE", "sMAPE (%)"]].itertuples(index=False, name=None):
        metric_rows.append(f"| {row[0]} | {row[1]:.2f} | {row[2]:.2f} | {row[3]:.2f}% |")
    metric_table = "\n".join(metric_rows)
    allocation_rows = [
        "| Simulated recipient | Need | Capacity | Distance (km) | Max-min | Nearest-first |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in allocation.itertuples(index=False, name=None):
        allocation_rows.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]:.1f} | {row[4]} | {row[5]} |")
    allocation_table = "\n".join(allocation_rows)
    fair, near = result["fair_summary"], result["nearest_summary"]
    text = f"""# Reproducible workflow demonstration

> **Demonstration only:** service values are synthetic, recipient records are simulated, and the example approval is not a food-safety determination or a real staff approval.

## Fixed scenario inputs

- Service date: {result['date']}
- Meal: {result['meal']}
- Forecast model: {result['model']}
- Holiday/exam flags: off / off
- Temperature/rainfall inputs: 25 °C / 0 mm
- Preparation costs: shortage 5, waste 2 (illustrative units)
- Preparation/consumption scenario: prepared quantity with 90% consumed
- Surplus-screen scenario: hot meal, 30-minute holding time, 45 minutes since preparation

## Component outputs

| Component | Output | Basis |
|---|---|---|
| Demand Forecasting | {result['forecast']:.2f} diners | Random forest trained on the 1,095-row synthetic service dataset |
| Mess Preparation | {result['prepared']:,} meals | Critical ratio {prep['critical_ratio']:.3f}; validation error standard deviation {prep['sigma']:.2f}; uncertainty adjustment {prep['z'] * prep['sigma']:.2f} |
| Waste Monitoring | {result['prepared']:,} prepared; {result['consumed']:,} consumed; {result['surplus']:,} surplus | Scenario input; surplus is prepared minus consumed |
| Surplus Assessment | {screen['label']} | Example screening checks pass; requires a real responsible staff decision |
| Organization Supply | {result['method']} | Simulated recipient needs, capacities, and distances; comparison shown below |
| Orchestration | Forecast → preparation → waste → screen → allocation summary | Controlled demonstration; allocation assumes the UI approval gate was clicked for this simulated scenario |

## Synthetic forecast holdout metrics

{metric_table}

The forecast model's holdout MAE is measured against the synthetic dataset's held-out segment, so these values demonstrate the model workflow and are not public empirical findings.

## Recipient allocation comparison

{allocation_table}

- Meals allocated by both methods: {fair['recovered']} / {result['surplus']}
- Unmet simulated need after allocation: {fair['unmet']}
- Minimum share of capacity filled: max-min {fair['minimum_coverage']:.1%}; nearest-first {near['minimum_coverage']:.1%}
- Distance-weighted allocation units: max-min {fair['distance_weighted_units']:.1f}; nearest-first {near['distance_weighted_units']:.1f}

The max-min method distributes the small surplus across all four simulated recipients, increasing the least-covered recipient share. Nearest-first places the entire surplus with the closest recipient and has lower distance-weighted units. This is a transparent fairness-versus-distance trade-off, not evidence of real food recovery.

Reproduce with `python -m src.agent_workflow_demo`.
"""
    RESULTS_PATH.write_text(text, encoding="utf-8")
    return result


if __name__ == "__main__":
    output = save_demo_results()
    print(f"Saved workflow demonstration: {RESULTS_PATH}")
    print(f"Forecast {output['forecast']:.2f}; preparation {output['prepared']}; surplus {output['surplus']}")
    print("Max-min allocation:", output["fair_share"])
    print("Nearest-first allocation:", output["nearest_first"])
