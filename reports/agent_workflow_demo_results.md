# Reproducible workflow demonstration

> **Demonstration only:** service values are synthetic, recipient records are simulated, and the example approval is not a food-safety determination or a real staff approval.

## Fixed scenario inputs

- Service date: 2026-01-01
- Meal: Lunch
- Forecast model: Random forest
- Holiday/exam flags: off / off
- Temperature/rainfall inputs: 25 °C / 0 mm
- Preparation costs: shortage 5, waste 2 (illustrative units)
- Preparation/consumption scenario: prepared quantity with 90% consumed
- Surplus-screen scenario: hot meal, 30-minute holding time, 45 minutes since preparation

## Component outputs

| Component | Output | Basis |
|---|---|---|
| Demand Forecasting | 556.45 diners | Random forest trained on the 1,095-row synthetic service dataset |
| Mess Preparation | 574 meals | Critical ratio 0.714; validation error standard deviation 30.56; uncertainty adjustment 17.30 |
| Waste Monitoring | 574 prepared; 517 consumed; 57 surplus | Scenario input; surplus is prepared minus consumed |
| Surplus Assessment | eligible for assessment | Example screening checks pass; requires a real responsible staff decision |
| Organization Supply | Max-min recipient coverage, then nearest-distance allocation | Simulated recipient needs, capacities, and distances; comparison shown below |
| Orchestration | Forecast → preparation → waste → screen → allocation summary | Controlled demonstration; allocation assumes the UI approval gate was clicked for this simulated scenario |

## Synthetic forecast holdout metrics

| Model | MAE | RMSE | sMAPE |
|---|---:|---:|---:|
| Linear regression | 20.26 | 25.61 | 5.48% |
| XGBoost | 23.05 | 29.40 | 6.24% |
| Random forest | 25.20 | 31.48 | 6.70% |
| Moving average (7 day) | 37.68 | 46.80 | 9.81% |
| Historical average | 85.55 | 103.41 | 21.82% |

The forecast model's holdout MAE is measured against the synthetic dataset's held-out segment, so these values demonstrate the model workflow and are not public empirical findings.

## Recipient allocation comparison

| Simulated recipient | Need | Capacity | Distance (km) | Max-min | Nearest-first |
|---|---:|---:|---:|---:|---:|
| Community kitchen | 90 | 95 | 2.4 | 17 | 0 |
| Student support centre | 75 | 70 | 1.2 | 13 | 57 |
| Local shelter | 80 | 85 | 4.1 | 15 | 0 |
| Neighbourhood pantry | 65 | 60 | 3.0 | 12 | 0 |

- Meals allocated by both methods: 57 / 57
- Unmet simulated need after allocation: 253
- Minimum share of capacity filled: max-min 18.6%; nearest-first 0.0%
- Distance-weighted allocation units: max-min 153.9; nearest-first 68.4

The max-min method distributes the small surplus across all four simulated recipients, increasing the least-covered recipient share. Nearest-first places the entire surplus with the closest recipient and has lower distance-weighted units. This is a transparent fairness-versus-distance trade-off, not evidence of real food recovery.

Reproduce with `python -m src.agent_workflow_demo`.
