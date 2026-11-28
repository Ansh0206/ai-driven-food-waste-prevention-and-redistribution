# MessWise — food operations decision support

MessWise is a local Streamlit web app for exploring a prevention-first food-service workflow: forecast demand, plan preparation, measure leftovers, screen surplus for staff assessment, and compare recipient allocations.

> **Data integrity:** The included service and recipient datasets are synthetic/simulated. They are not Galgotias University records, evidence of real performance, or a food-safety determination. Real institutional data access is not confirmed. Uploaded files are labelled as source-unverified.

## Frontend and workflow

- **Overview:** service coverage, prepared/consumed/leftover trend, next-service scenario and the decision loop.
- **Demand forecast:** chronological 70/15/15 comparison of historical and moving-average baselines, linear regression, random forest and XGBoost; interactive service date, meal, weather and calendar inputs.
- **Kitchen plan:** change shortage and waste costs, see the critical-ratio recommendation and holdout trade-off, then download the plan.
- **Public benchmark results:** train linear regression, random forest and XGBoost on an attributed, measured external school-dining dataset; select by validation MAE and report all results on a later untouched test period.
- **Agent orchestration:** run one service scenario across demand forecasting, preparation planning, waste measurement, surplus assessment, staff approval, and simulated recipient allocation; review the combined recommendation at the end.
- **Surplus & safety:** enter prepared and consumed amounts, inspect example screening checks, and record staff approval for the exact scenario.
- **Redistribution:** approval-gated, editable recipient needs/capacities/distances; compare PuLP allocation with a nearest-first baseline.
- **Data & quality:** inspect schema, coverage, duplicate service rows, quantity checks and records; download the active dataset.
- **CSV upload:** select an approved service-level CSV in the sidebar. Required fields and quantity consistency are validated before analysis. Do not include personally identifying student data.

## Architecture

```text
app.py                     Streamlit entry point
.streamlit/config.toml     Shared colour theme
src/dashboard.py           Page layout, interactions and presentation
src/data_service.py        Dataset loading, validation and quality summaries
src/make_data.py           Deterministic synthetic service-data generator
src/forecast.py            Chronological model comparison and scenario forecasts
src/public_benchmark.py    Reproducible experiment on the attributed Finland dataset
src/prepare.py             Cost-sensitive preparation quantity
src/surplus.py             Assessment-only screening rules
src/allocate.py            PuLP allocation and greedy baseline
data/synthetic_mess_data.csv
data/recipient_scenario_synthetic.csv
data/finland_school_food_waste_2024_2025.xlsx
reports/finland_public_benchmark_results.md
```

The agent workflow is a modular decision-support prototype: forecasting, preparation, surplus screening, and recipient allocation are implemented as model- or rule-based components and coordinated by the dashboard. They are not independent autonomous AI agents. Food-safety decisions remain with qualified staff, and the default recipient scenario is simulated.

## Included data

- `data/synthetic_mess_data.csv`: 365 days × three meal periods (1,095 service rows), generated with seed 42. It includes calendar and weather signals, attendance, demand, preparation, consumption, leftovers, discards and the `SYNTHETIC` label.
- `data/recipient_scenario_synthetic.csv`: four simulated recipient records with needs, capacities and distances; every row is marked `SIMULATED`.
- `data/finland_school_food_waste_2024_2025.xlsx`: measured public data from one Finnish secondary school (155 school days), published on Zenodo under CC BY 4.0. Attribution: Kuusisto, A., Latva, J., & Wilén, E. (2026), DOI [10.5281/zenodo.20825233](https://doi.org/10.5281/zenodo.20825233). This is an external benchmark, not local college data.
- Recreate the service CSV with `python src\make_data.py`.
- Refit the three public benchmark models and regenerate result files with `python src\public_benchmark.py`.

The service CSV contract requires: `date`, `meal_period`, `menu_category`, `expected_attendance`, `demand`, `prepared_qty`, `consumed_qty`, `leftover_qty`, `is_weekend`, `is_holiday`, `is_exam_day`, `temperature`, and `rainfall`. The validator checks non-negative quantities, consumed ≤ prepared, and `leftover_qty = prepared_qty − consumed_qty`. Extra columns are preserved.

## Run on Windows

Python 3.12 is recommended. In the project folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\make_data.py
python -m streamlit run app.py
```

Open the local address printed by Streamlit, usually `http://localhost:8501`. If activation is blocked, use the environment interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Interpretation and limitations

Synthetic values are illustrative and hand-designed, not calibrated to an institutional mess. The public benchmark contains 155 observations from one school; its final 24-day test period includes the dataset's 20-day intervention phase. Results are specific to this short external series and do not validate performance at Galgotias. The safety checks are placeholders that qualified staff must replace with approved procedures. Staff approval is session-level demo state. Recipient locations, demand and capacities are simulated; there is no live messaging, dispatch or vehicle-routing service. Do not claim local or general real-world effectiveness from this prototype.
