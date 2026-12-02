# MessWise — food operations decision support

MessWise is a local Streamlit web app for exploring a prevention-first food-service workflow: forecast demand, plan preparation, measure leftovers, screen surplus for staff assessment, and compare recipient allocations.

> **Data integrity:** The included service and recipient datasets are synthetic/simulated. They are not Galgotias University records, evidence of real performance, or a food-safety determination. Real institutional data access is not confirmed. Uploaded files are labelled as source-unverified.

## Frontend and workflow

- **Overview:** service coverage, prepared/consumed/leftover trend, next-service scenario and the decision loop.
- **Demand forecast:** chronological 70/15/15 comparison of historical and moving-average baselines, linear regression, random forest and XGBoost; interactive service date, meal, weather and calendar inputs.
- **Kitchen plan:** change shortage and waste costs, see the critical-ratio recommendation and holdout trade-off, then download the plan.
- **Public benchmark results:** train linear regression, random forest and XGBoost on an attributed, measured external school-dining dataset; select by validation MAE and report all results on a later untouched test period.
- **Public food & routing evidence:** measure leftovers by course and estimate remaining mass on FLIC data; compare distance-first and perishable-first pickup assignments on the FoodGo scheduling benchmark.
- **Agent orchestration:** run one service scenario across demand forecasting, preparation planning, waste measurement, surplus assessment, staff approval, and simulated recipient allocation; review the combined recommendation at the end.
- **Surplus & safety:** enter prepared and consumed amounts, inspect example screening checks, and record staff approval for the exact scenario.
- **Redistribution:** approval-gated recipient allocation; compare max-min coverage with a nearest-first baseline using simulated needs, capacities, and distances.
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
src/public_resource_benchmarks.py Reproducible FLIC leftover-mass and FoodGo pickup benchmarks
src/agent_workflow_demo.py Reproducible fixed workflow demonstration
scripts/build_first_draft_docx.py Build the formatted Word research draft from Markdown
src/prepare.py             Cost-sensitive preparation quantity
src/surplus.py             Assessment-only screening rules
src/allocate.py            Max-min coverage allocation and nearest-first baseline
data/synthetic_mess_data.csv
data/recipient_scenario_synthetic.csv
data/finland_school_food_waste_2024_2025.xlsx
data/external/flic/FLIC_grams.csv
data/external/flic/FLIC_menu.csv
data/external/foodgo/foodgo-orders.csv
data/external/foodgo/foodgo-volunteers.csv
reports/finland_public_benchmark_results.md
reports/public_food_leftover_and_logistics_results.md
reports/agent_workflow_demo_results.md
data/agent_workflow_demo_allocation.csv
reports/first_paper_draft.md
reports/MessWise_First_Draft.docx
```

The agent workflow is a modular decision-support prototype: forecasting, preparation, surplus screening, and recipient allocation are implemented as model- or rule-based components and coordinated by the dashboard. They are not independent autonomous AI agents. Food-safety decisions remain with qualified staff, and the default recipient scenario is simulated.

## Included data

- `data/synthetic_mess_data.csv`: 365 days × three meal periods (1,095 service rows), generated with seed 42. It includes calendar and weather signals, attendance, demand, preparation, consumption, leftovers, discards and the `SYNTHETIC` label.
- `data/recipient_scenario_synthetic.csv`: four simulated recipient records with needs, capacities and distances; every row is marked `SIMULATED`.
- `data/finland_school_food_waste_2024_2025.xlsx`: measured public data from one Finnish secondary school (155 school days), published on Zenodo under CC BY 4.0. Attribution: Kuusisto, A., Latva, J., & Wilén, E. (2026), DOI [10.5281/zenodo.20825233](https://doi.org/10.5281/zenodo.20825233). This is an external benchmark, not local college data.
- `data/external/flic/`: FLIC measured tray-mass/pixel data and menu mapping (401 paired tray records, Italy), CC BY 4.0. DOI [10.3390/app16115465](https://doi.org/10.3390/app16115465). It measures plate leftovers; it cannot determine if kitchen food is safe to donate.
- `data/external/foodgo/`: FoodGo pickup/drop-off test requests and volunteer capacity/availability (500 requests, 50 volunteers), CC BY 4.0. DOI [10.5281/zenodo.3801643](https://doi.org/10.5281/zenodo.3801643). It supports scheduling experiments, not live operations.
- Recreate the service CSV with `python src\make_data.py`.
- Refit the three public benchmark models and regenerate result files with `python src\public_benchmark.py`.
- Reproduce the FLIC leftover-mass and FoodGo pickup-assignment benchmarks with `python -m src.public_resource_benchmarks`.
- Reproduce the fixed synthetic agent workflow and allocation result with `python -m src.agent_workflow_demo`.
- Rebuild the Word paper draft from its Markdown source with `python scripts\build_first_draft_docx.py` (requires `python-docx`).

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

Synthetic values are illustrative and hand-designed, not calibrated to an institutional mess. The Finland benchmark contains 155 observations from one school and its final 24-day test period includes the dataset's 20-day intervention phase. FLIC is a short tray-leftover dataset; its pixel-based mass estimates do not identify safe surplus. FoodGo is a scheduling test dataset; the demo assigns at most one run per volunteer and uses straight-line distance with an assumed speed, not roads or traffic. None of these sources provide current local kitchen quantities, recipient demand, or driver availability. The safety checks are placeholders that qualified staff must replace with approved procedures. Staff approval is session-level demo state. Do not claim local or general real-world effectiveness from this prototype.
