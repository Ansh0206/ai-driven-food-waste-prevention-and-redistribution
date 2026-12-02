"""Presentation layer for the food prevention and redistribution prototype."""
from datetime import timedelta
from html import escape
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

from src.allocate import allocation_summary, greedy_allocate, optimize_allocate
from src.data_service import dataset_quality, load_demo_dataset, load_recipient_scenario, validate_dataset
from src.forecast import compare_models, predict_scenario
from src.prepare import outcomes, recommend_quantity
from src.public_benchmark import TARGETS, run_benchmark
from src.public_resource_benchmarks import run_flic_benchmark, run_foodgo_benchmark
from src.surplus import assess_surplus

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_mess_data.csv"
RECIPIENT_PATH = ROOT / "data" / "recipient_scenario_synthetic.csv"
MEAL_ICONS = {"Breakfast": "☀️", "Lunch": "🍲", "Dinner": "🌙"}


def _styles():
    st.markdown("""
    <style>
      :root { --ink:#182c2a; --muted:#637572; --mint:#e5f2ed; --line:#e5ece9; --green:#19775c; --gold:#d08c35; }
      html, body, [class*="css"] { font-family:'Segoe UI',Arial,sans-serif; }
      .stApp { background: #f6f8f7; }
      [data-testid="stHeader"] { background:rgba(246,248,247,.9); }
      [data-testid="stSidebar"] { background: #102c2a; }
      [data-testid="stSidebar"] * { color:#edf5f1; }
      [data-testid="stSidebar"] [data-testid="stFileUploader"] label { color:#edf5f1; }
      .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
      h1,h2,h3 { color:var(--ink); font-family:'Segoe UI',Arial,sans-serif; letter-spacing:-.035em; }
      h1 { font-size:2.35rem !important; font-weight:800 !important; }
      h2 { font-size:1.65rem !important; font-weight:750 !important; }
      h3 { font-size:1.16rem !important; font-weight:700 !important; }
      p, li { color:#435753; }
      [data-testid="stMetric"] { background:white; border:1px solid var(--line); padding:18px 20px; border-radius:16px; box-shadow:0 4px 16px rgba(25,55,48,.035); }
      [data-testid="stMetricLabel"] { color:var(--muted); font-weight:600; }
      [data-testid="stMetricValue"] { color:var(--ink); font-family:'Segoe UI',Arial,sans-serif; font-weight:800; }
      [data-testid="stTabs"] button { font-weight:650; }
      [data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
      div.stButton > button[kind="primary"] { background:#19775c; border:0; border-radius:10px; font-weight:700; }
      div.stButton > button { border-radius:10px; font-weight:650; }
      .hero { background:linear-gradient(115deg,#123c35,#1d7459 70%,#5f9c74); padding:30px 34px; border-radius:22px; color:#f5fbf7; margin:0 0 22px 0; box-shadow:0 14px 36px rgba(19,66,53,.14); }
      .hero h1 { color:#fff; margin:.15rem 0 .5rem 0; }
      .hero p { color:#dbece4; max-width:780px; font-size:1.02rem; margin:0; }
      .eyebrow { color:#bde5cf; font-size:.76rem; font-weight:800; letter-spacing:.16em; text-transform:uppercase; }
      .status-pill { display:inline-block; background:#e8f4ee; border:1px solid #c8e2d5; color:#216347; border-radius:999px; padding:5px 10px; font-size:.76rem; font-weight:750; }
      .notice { background:#fff8ea; border:1px solid #f2dfb7; border-left:5px solid #d7973e; padding:14px 17px; border-radius:12px; color:#6d5123; margin:16px 0 22px; }
      .section-intro { color:#60716e; margin-top:-9px; margin-bottom:20px; }
      .soft-card { background:#fff; border:1px solid var(--line); border-radius:16px; padding:20px 22px; height:100%; }
      .soft-card h3 { margin:0 0 8px; }
      .soft-card p { margin:0; color:#657874; font-size:.94rem; }
      .step { display:flex; gap:12px; align-items:flex-start; padding:12px 0; border-bottom:1px solid var(--line); }
      .step:last-child { border:0; }
      .step-number { width:28px; height:28px; display:grid; place-items:center; background:var(--mint); color:#1b6b54; border-radius:9px; font-weight:800; flex:0 0 28px; }
      .step-copy strong { color:var(--ink); }
      .step-copy span { display:block; color:#6b7c78; font-size:.88rem; margin-top:2px; }
      .caption-muted { color:#71817e; font-size:.84rem; }
      .sidebar-brand { padding:8px 2px 18px; border-bottom:1px solid rgba(255,255,255,.16); margin-bottom:18px; }
      .sidebar-brand b { display:block; font-family:'Segoe UI',Arial,sans-serif; font-size:1.12rem; color:white; }
      .sidebar-brand span { color:#b5cdc3; font-size:.82rem; }
      footer { visibility:hidden; }
    </style>
    """, unsafe_allow_html=True)


@st.cache_data(show_spinner="Comparing demand models on chronological splits…")
def _forecast(frame: pd.DataFrame):
    return compare_models(frame)


@st.cache_data(show_spinner="Training three models on the public measured dataset…")
def _public_benchmark():
    return run_benchmark()


def _dataset_from_sidebar():
    with st.sidebar:
        st.markdown('<div class="sidebar-brand"><b>🌿 MessWise</b><span>Food operations decision support</span></div>', unsafe_allow_html=True)
        st.markdown("### Data workspace")
        mode = st.radio("Choose a dataset", ["Synthetic demo", "Upload CSV"], label_visibility="collapsed")
        upload = None
        source = "SYNTHETIC DEMO"
        if mode == "Upload CSV":
            upload = st.file_uploader("Upload an approved service-level CSV", type=["csv"], help="Required columns and quantity checks are listed on the Data & quality page.")
            st.caption("Uploaded source and privacy are not verified by this app. Avoid personal student information.")
        if upload is None:
            frame = load_demo_dataset(DATA_PATH)
            if mode == "Upload CSV":
                st.info("Choose a CSV to use it. The synthetic demo dataset remains active until then.")
        else:
            try:
                frame = validate_dataset(pd.read_csv(upload))
                source = "UPLOADED · SOURCE NOT VERIFIED"
            except Exception as exc:
                st.error(f"This file could not be loaded: {exc}")
                st.stop()
        st.markdown("---")
        pages = ["Overview", "Agent orchestration", "Demand forecast", "Kitchen plan", "Public benchmark results", "Public food & routing evidence", "Surplus & safety", "Redistribution", "Data & quality"]
        page = st.radio("WORKSPACE", pages, index=pages.index("Public benchmark results"), label_visibility="visible")
    return frame, source, page


def _header(source: str, title: str, subtitle: str):
    st.markdown(f"""<div class="hero"><div class="eyebrow">{source}</div><h1>{title}</h1><p>{subtitle}</p></div>""", unsafe_allow_html=True)
    if source.startswith("SYNTHETIC"):
        st.markdown('<div class="notice"><strong>Demonstration data:</strong> Every record and result here is synthetic or simulated. It is not measured mess performance, a food-safety determination, or evidence that the approach works in operation.</div>', unsafe_allow_html=True)
    elif source.startswith("UPLOADED"):
        st.markdown('<div class="notice"><strong>Uploaded data:</strong> The file source is not verified by this app. Review permissions, data quality and provenance before interpreting its results.</div>', unsafe_allow_html=True)


def _scenario_controls(data: pd.DataFrame, metrics: pd.DataFrame | None):
    meals = sorted(data["meal_period"].dropna().unique().tolist())
    with st.sidebar:
        st.markdown("### Next service scenario")
        default_date = data["date"].max().date() + timedelta(days=1)
        service_date = st.date_input("Service date", value=default_date)
        meal = st.selectbox("Meal period", meals, format_func=lambda name: f"{MEAL_ICONS.get(name, '🍽️')}  {name}")
        temperature = st.slider("Temperature (°C)", min_value=-5.0, max_value=50.0, value=25.0, step=0.5)
        rainfall = st.slider("Rainfall (mm)", min_value=0.0, max_value=100.0, value=0.0, step=1.0)
        is_holiday = st.checkbox("Holiday service", value=False)
        is_exam = st.checkbox("Exam period", value=False)
        choices = metrics["Model"].tolist() if metrics is not None else ["Historical average", "Moving average (7 day)"]
        preferred = "Random forest" if "Random forest" in choices else choices[0]
        if st.session_state.get("scenario_model") not in choices:
            st.session_state.scenario_model = preferred
        model = st.selectbox("Forecast model", choices, index=choices.index(st.session_state.scenario_model), key="scenario_model")
    history = data[data["meal_period"] == meal].sort_values("date")["demand"].tail(7).to_numpy()
    prediction = None
    if metrics is not None and data["date"].nunique() >= 30:
        details = st.session_state.get("forecast_details")
        if details is not None:
            prediction = predict_scenario(details, model, service_date, meal, is_holiday,
                                          is_exam, temperature, rainfall, history)
    return {"date": service_date, "meal": meal, "temperature": temperature, "rainfall": rainfall,
            "holiday": is_holiday, "exam": is_exam, "model": model, "history": history,
            "prediction": prediction}


def _overview(data: pd.DataFrame, quality: dict, scenario: dict):
    st.subheader("Today’s operating picture")
    st.markdown('<div class="section-intro">A single workflow connects demand planning, measured surplus, human assessment and recipient allocation.</div>', unsafe_allow_html=True)
    waste_rate = quality["total_leftover"] / max(quality["total_prepared"], 1) * 100
    cols = st.columns(4)
    cols[0].metric("Service records", f"{quality['rows']:,}", f"{quality['meal_periods']} meal periods")
    cols[1].metric("Coverage", f"{(quality['end'] - quality['start']).days + 1:,} days", f"{quality['start']} to {quality['end']}")
    cols[2].metric("Meals prepared", f"{quality['total_prepared']:,}")
    cols[3].metric("Leftover share", f"{waste_rate:.1f}%", f"{quality['total_leftover']:,} meals recorded")
    left, right = st.columns([1.5, 1])
    with left:
        st.markdown("#### Prepared, consumed and leftover")
        daily = data.groupby("date")[["prepared_qty", "consumed_qty", "leftover_qty"]].sum().tail(60)
        daily.columns = ["Prepared", "Consumed", "Leftover"]
        st.area_chart(daily, height=300, color=["#9dbdb0", "#218565", "#e7b365"])
        st.caption("Daily quantities over the most recent 60 days in the selected dataset.")
    with right:
        st.markdown("#### Next service")
        prediction_label = f"{scenario['prediction']:.0f} meals" if scenario["prediction"] is not None else "Not available"
        display_date = escape(str(scenario["date"]))
        display_meal = escape(str(scenario["meal"]))
        display_model = escape(str(scenario["model"]))
        st.markdown(f'<div class="soft-card"><span class="status-pill">{display_date} · {display_meal}</span><h2 style="margin:16px 0 4px">{escape(prediction_label)}</h2><p>Scenario forecast from {display_model}, using the conditions in the sidebar.</p></div>', unsafe_allow_html=True)
        st.markdown("#### The decision loop")
        steps = [("01", "Predict", "Estimate demand before preparation."), ("02", "Prepare", "Balance shortage and waste costs."), ("03", "Measure", "Record what was prepared and consumed."), ("04", "Assess", "Screen surplus for staff assessment."), ("05", "Redistribute", "Allocate only after staff approval."), ("06", "Learn", "Compare outcomes with baselines.")]
        for number, name, description in steps:
            st.markdown(f'<div class="step"><div class="step-number">{number}</div><div class="step-copy"><strong>{name}</strong><span>{description}</span></div></div>', unsafe_allow_html=True)


def _forecast_page(data: pd.DataFrame, metrics: pd.DataFrame | None, details: dict | None, scenario: dict):
    st.subheader("Demand forecast")
    st.markdown('<div class="section-intro">Compare simple baselines and machine-learning models on time-ordered data, then explore a future-service scenario.</div>', unsafe_allow_html=True)
    if metrics is None or details is None:
        st.warning("Forecast comparison needs at least 30 distinct dates and one row per date and meal period. Review the active dataset before forecasting.")
        return
    a, b, c = st.columns(3)
    a.metric("Selected scenario", f"{scenario['prediction']:.0f} meals", scenario["model"])
    a2, b2, c2 = st.columns(3)
    a2.metric("Training ends", details["split_dates"][0])
    b2.metric("Validation ends", details["split_dates"][1])
    c2.metric("Test begins", details["split_dates"][2])
    st.markdown("#### Holdout model comparison")
    st.dataframe(metrics.style.format({"MAE": "{:.1f}", "RMSE": "{:.1f}", "sMAPE (%)": "{:.1f}", "Fit time (s)": "{:.2f}"}), use_container_width=True, hide_index=True)
    st.caption("The test period is the final 15% of dates. It is not shuffled. Metrics describe this selected dataset only.")
    chosen_meal = st.selectbox("Show test-period service", sorted(details["test"]["meal_period"].unique()), key="forecast_chart_meal")
    model_name = scenario["model"]
    test = details["test"]
    mask = test["meal_period"].to_numpy() == chosen_meal
    chart = pd.DataFrame({"Actual demand": details["actual"][mask], "Forecast": details["predictions"][model_name][mask]}, index=pd.to_datetime(test.loc[mask, "date"]))
    chart.index.name = "Service date"
    st.line_chart(chart, height=340, color=["#163f38", "#e39d47"])
    st.info("Scenario drivers can be changed in the sidebar. Weather and calendar values are inputs; the forecast is a decision aid, not a guaranteed count.")


def _kitchen_page(data: pd.DataFrame, metrics: pd.DataFrame | None, details: dict | None, scenario: dict, source: str):
    st.subheader("Kitchen preparation plan")
    st.markdown('<div class="section-intro">Use a transparent cost ratio to choose a preparation quantity around the demand forecast.</div>', unsafe_allow_html=True)
    if metrics is None or details is None or scenario["prediction"] is None:
        st.warning("A forecast scenario is unavailable. Check the dataset coverage and required columns.")
        return
    left, right = st.columns([1, 1.2])
    with left:
        cu = st.number_input("Shortage cost per meal (Cu)", min_value=0.01, value=5.0, step=0.5, help="Relative cost of preparing one meal too few.")
        co = st.number_input("Waste cost per meal (Co)", min_value=0.01, value=2.0, step=0.5, help="Relative cost of preparing one meal too many.")
        errors = details["validation_errors"].get(scenario["model"], details["validation_errors"]["Historical average"])
        recommendation = recommend_quantity(scenario["prediction"], errors, cu, co)
        st.metric("Recommended preparation", f"{recommendation['quantity']:,} meals", f"Forecast {scenario['prediction']:.0f} + uncertainty buffer")
        st.write(f"Critical ratio **{recommendation['critical_ratio']:.2f}** · z-score **{recommendation['z']:.2f}** · validation error σ **{recommendation['sigma']:.1f} meals**")
        st.caption("This cost-sensitive quantity assumes a normal error spread. Costs and assumptions need staff review before operational use.")
        plan = pd.DataFrame([{"service_date": scenario["date"], "meal_period": scenario["meal"], "model": scenario["model"], "forecast_meals": round(scenario["prediction"], 1), "recommended_preparation": recommendation["quantity"], "shortage_cost_Cu": cu, "waste_cost_Co": co, "data_status": source}])
        st.download_button("Download this kitchen plan", plan.to_csv(index=False).encode("utf-8"), "kitchen_plan_scenario.csv", "text/csv", type="primary")
    with right:
        st.markdown("#### Cost trade-off on the holdout period")
        test = details["test"]
        mask = test["meal_period"].to_numpy() == scenario["meal"]
        actual = details["actual"][mask]
        forecast = details["predictions"][scenario["model"]][mask]
        baseline_prep = np.ceil(forecast * 1.08)
        recommended_prep = np.maximum(0, np.ceil(forecast + recommendation["z"] * recommendation["sigma"]))
        base = outcomes(actual, baseline_prep)
        tuned = outcomes(actual, recommended_prep)
        comparison = pd.DataFrame({"8% buffer": [base["waste"].sum(), base["shortage"].sum()], "Cost-sensitive": [tuned["waste"].sum(), tuned["shortage"].sum()]}, index=["Leftover meals", "Short meals"])
        st.bar_chart(comparison, height=300, color=["#a9cbbd", "#1c805f"])
        st.caption("Both policies are applied to the same synthetic or uploaded holdout. Their totals are retrospective comparisons, not future guarantees.")


def _surplus_page(data: pd.DataFrame, scenario: dict, source: str):
    st.subheader("Surplus assessment")
    st.markdown('<div class="section-intro">Screen surplus against example demo rules, then record a human decision before viewing redistribution.</div>', unsafe_allow_html=True)
    st.markdown('<div class="notice"><strong>Safety boundary:</strong> This tool never determines that food is safe. The example thresholds are placeholders for a qualified institution to replace with its approved procedure.</div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### Record service quantities")
        prepared = st.number_input("Prepared quantity", min_value=0, max_value=10000, value=int(round(scenario["prediction"] or 300)), step=5, key="surplus_prepared")
        consumed = st.number_input("Consumed quantity", min_value=0, max_value=prepared, value=min(prepared, int(round(prepared * .90))), step=5, key="surplus_consumed")
        category = st.selectbox("Food category", ["Hot meal", "Bakery", "Whole fruit", "Other"], key="surplus_category")
        hold = st.number_input("Holding time (minutes)", min_value=0, max_value=720, value=30, step=5, key="surplus_holding")
        elapsed = st.number_input("Time since preparation (minutes)", min_value=0, max_value=720, value=45, step=5, key="surplus_elapsed")
    leftover = max(0, prepared - consumed)
    screen = assess_surplus(category, hold, elapsed)
    eligible = screen["eligible"] and leftover > 0
    with right:
        st.markdown("#### Screening result")
        st.metric("Unconsumed quantity", f"{leftover:,} meals")
        st.write(f"Assessment label: **{screen['label'] if leftover else 'no surplus recorded'}**")
        for label, passed in screen["checks"].items():
            st.write(("✅ " if passed else "⚠️ ") + label)
        st.info(screen["note"])
        token = (source, str(scenario["date"]), scenario["meal"], int(prepared), int(consumed), category, int(hold), int(elapsed))
        if st.button("Record staff approval for this scenario", type="primary", disabled=not eligible):
            st.session_state.approved_surplus_scenario = token
        approved = eligible and st.session_state.get("approved_surplus_scenario") == token
        st.session_state.staff_approved_current = approved
        if approved:
            st.success("Staff approval recorded for this exact scenario in this app session.")
        else:
            st.caption("Approval is invalidated automatically when any approved quantity or screening input changes.")


def _public_results_page():
    st.subheader("Public measured-data benchmark")
    st.markdown('<div class="section-intro">Train three models on observed school-dining records. Select a model using validation data, then report its performance on a later held-out test period.</div>', unsafe_allow_html=True)
    st.markdown('<div class="notice"><strong>Scope:</strong> This external dataset is from a secondary school in Finland, not Galgotias University or a college mess. It supports an honest public-data benchmark, not a claim about your institution.</div>', unsafe_allow_html=True)

    st.markdown("#### Dataset and attribution")
    left, right = st.columns([1.35, 1])
    with left:
        st.write("**Kuusisto, A., Latva, J., & Wilén, E. (2026).** *Food waste dataset: secondary school in Finland 2024–2025.* Zenodo. [DOI: 10.5281/zenodo.20825233](https://doi.org/10.5281/zenodo.20825233). Licensed under CC BY 4.0.")
        st.caption("Dataset description reports 155 school days, diner counts, a 25-menu lunch cycle, kitchen/serving waste, and plate waste. The last 20 observations are an intervention period. One kitchen/serving waste label is missing in training; it is excluded for that target only. Validation and test labels are complete.")
    with right:
        public_data = _public_benchmark()["data"]
        st.markdown(f'<div class="soft-card"><span class="status-pill">MEASURED PUBLIC OBSERVATIONS</span><h2 style="margin:16px 0 4px">{len(public_data)} school days</h2><p>{public_data["date"].min().date()} to {public_data["date"].max().date()} · single-site data</p></div>', unsafe_allow_html=True)

    if st.button("Retrain all three models", help="Reruns the fixed chronological experiment with the same features and settings."):
        _public_benchmark.clear()
        public_data = _public_benchmark()["data"]
    result = _public_benchmark()
    results, predictions, split = result["results"], result["predictions"], result["split"]

    st.markdown("#### Chronological experiment")
    a, b, c = st.columns(3)
    a.metric("Training", f"{split['n_train']} days", f"through {split['train_end']}")
    b.metric("Validation", f"{split['n_validation']} days", f"{split['validation_start']} – {split['validation_end']}")
    c.metric("Final test", f"{split['n_test']} days", f"{split['test_start']} – {split['test_end']}")
    st.caption("Known-at-planning features only: menu-cycle ID, weekday, month and service order. No weather or academic calendar values are invented. Models: linear regression, random forest, XGBoost. Baselines: historical mean and last-seven-service mean. Validation MAE selects among the three trained models; the test set is held out.")

    target = st.selectbox("Measured outcome", list(TARGETS), format_func=lambda key: f"{TARGETS[key]['label']} ({TARGETS[key]['unit']})")
    counts = result["target_observations"][target]
    st.caption(f"Labeled observations for this outcome: {counts['train']} training, {counts['validation']} validation, and {counts['test']} final test.")
    target_rows = results[results["Target"] == target].copy()
    selected = result["selected_by_target"][target]
    selected_row = target_rows[target_rows["Model"] == selected].iloc[0]
    baseline_row = target_rows[target_rows["Model"] == "Last-7-service mean baseline"].iloc[0]
    chosen_mae = float(selected_row["Test MAE"])
    baseline_mae = float(baseline_row["Test MAE"])
    change_pct = (baseline_mae - chosen_mae) / baseline_mae * 100 if baseline_mae else 0.0
    x, y, z = st.columns(3)
    x.metric("Selected on validation", selected)
    y.metric("Selected model · test MAE", f"{chosen_mae:.2f} {TARGETS[target]['unit']}")
    z.metric("Last-7 mean · test MAE", f"{baseline_mae:.2f} {TARGETS[target]['unit']}", f"{change_pct:+.1f}% MAE reduction")

    st.markdown("#### Results for all models")
    columns = ["Model", "Selected by validation", "Validation MAE", "Validation RMSE", "Test MAE", "Test RMSE", "Test sMAPE (%)", "Fit time (s)"]
    st.dataframe(target_rows[columns].style.format({"Validation MAE": "{:.2f}", "Validation RMSE": "{:.2f}", "Test MAE": "{:.2f}", "Test RMSE": "{:.2f}", "Test sMAPE (%)": "{:.2f}", "Fit time (s)": "{:.3f}"}), use_container_width=True, hide_index=True)
    view_model = st.selectbox("Inspect test predictions", target_rows["Model"].tolist(), index=target_rows["Model"].tolist().index(selected))
    test_prediction = predictions[(predictions["Target"] == target) & (predictions["Model"] == view_model)].sort_values("date")
    chart = test_prediction.set_index("date")[["Actual", "Predicted"]]
    chart.index.name = "School date"
    st.line_chart(chart, height=320, color=["#163f38", "#e39d47"])
    st.dataframe(test_prediction[["date", "Actual", "Predicted", "Unit"]].round(2), use_container_width=True, hide_index=True)

    relation = f"{abs(change_pct):.1f}% lower than" if change_pct > 0 else f"{abs(change_pct):.1f}% higher than" if change_pct < 0 else "equal to"
    conclusion = (f"On this Finnish secondary-school dataset, {selected} had the lowest validation MAE among the three trained models for {TARGETS[target]['label']}. "
                 f"On the untouched 24-day test period, its MAE was {chosen_mae:.2f} {TARGETS[target]['unit']}, {relation} the last-seven-service mean baseline ({baseline_mae:.2f}). "
                 "This is a short, single-site external benchmark and does not establish performance at Galgotias University.")
    st.markdown("#### Evidence-based conclusion scaffold")
    st.info(conclusion)
    if target == "PW_g_per_diner":
        st.warning("The validation-selected XGBoost model is not the lowest-MAE model on the final test period. Report the validation selection rule and the full test table; do not choose a model after seeing test results.")
    else:
        best_test = target_rows.loc[target_rows["Test MAE"].idxmin()]
        if best_test["Model"] != selected:
            st.warning(f"{best_test['Model']} has the lowest final-test MAE, but it was not selected by validation. Keep {selected} as the selected model and report all test rows to avoid test-set selection.")
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download metrics", target_rows.to_csv(index=False).encode("utf-8"), f"finland_{target}_metrics.csv", "text/csv")
    d2.download_button("Download test predictions", test_prediction.to_csv(index=False).encode("utf-8"), f"finland_{target}_test_predictions.csv", "text/csv")
    d3.download_button("Download cleaned observations", public_data.to_csv(index=False).encode("utf-8"), "finland_school_food_waste_clean.csv", "text/csv")


@st.cache_data(show_spinner="Loading measured leftover and pickup-scheduling benchmarks…")
def _resource_benchmarks():
    return run_flic_benchmark(), run_foodgo_benchmark()


def _public_resource_page():
    st.subheader("Measured leftovers and pickup scheduling")
    st.markdown('<div class="section-intro">Two additional public datasets let us show measured food-leftover mass and a capacity/time-window-constrained redistribution assignment.</div>', unsafe_allow_html=True)
    st.markdown('<div class="notice"><strong>Read the evidence correctly:</strong> FLIC measures food left on diners’ trays; it cannot tell whether unserved kitchen food is safe to donate. FoodGo is a public test benchmark, not live donor, NGO, or driver data.</div>', unsafe_allow_html=True)
    flic, foodgo = _resource_benchmarks()
    selected = flic["results"].loc[flic["results"]["Selected by validation"]].iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("Measured tray records", f"{flic['source_rows']}", f"{flic['tray_days']} collection days · Italy")
    b.metric("Leftover mass estimate · test MAE", f"{selected['Test MAE (g per course item)']:.2f} g", f"{selected['Test RMSE (g per course item)']:.2f} g RMSE")
    c.metric("Donation requests", f"{foodgo['order_count']}", f"{foodgo['perishable_order_count']} marked perishable")
    d.metric("Volunteer records", f"{foodgo['volunteer_count']}", f"{foodgo['total_vehicle_capacity']} total capacity units")

    st.markdown("#### What food categories had measured plate leftovers?")
    course_results = flic["course_results"].copy()
    left, right = st.columns([1, 1.2])
    with left:
        st.dataframe(course_results[["Course", "served_mass_g", "measured_leftover_g", "leftover_share_of_served_pct", "mean_leftover_g_per_item"]].rename(columns={
            "served_mass_g": "Served mass (g)", "measured_leftover_g": "Leftover mass (g)",
            "leftover_share_of_served_pct": "Leftover / served (%)", "mean_leftover_g_per_item": "Mean per tray-course (g)"
        }).style.format({"Leftover / served (%)": "{:.1f}%", "Mean per tray-course (g)": "{:.1f}"}), use_container_width=True, hide_index=True)
    with right:
        st.bar_chart(course_results.set_index("Course")[["leftover_share_of_served_pct"]].rename(columns={"leftover_share_of_served_pct": "Leftover mass / served mass (%)"}), color="#19775c")
    st.caption("Measured plate leftovers after diners ate. Highest share in this dataset: side dishes (31.9%), followed by second course (22.5%). These are waste-measurement categories, not donation-suitability labels.")

    with st.expander("How well did image-derived pixels estimate leftover mass?"):
        st.write(f"The chronological split held out entire days. Validation selected **{flic['selected']}** using validation MAE; its final test MAE was **{selected['Test MAE (g per course item)']:.2f} g per course item** (WAPE {selected['Test WAPE (%)']:.1f}%).")
        st.dataframe(flic["results"].rename(columns={
            "Validation MAE (g per course item)": "Validation MAE (g/item)",
            "Test MAE (g per course item)": "Test MAE (g/item)",
            "Test RMSE (g per course item)": "Test RMSE (g/item)",
            "Test WAPE (%)": "Test WAPE (%)",
        })[["Method", "Selected by validation", "Validation MAE (g/item)", "Test MAE (g/item)", "Test RMSE (g/item)", "Test WAPE (%)"]].style.format({
            "Validation MAE (g/item)": "{:.2f}", "Test MAE (g/item)": "{:.2f}",
            "Test RMSE (g/item)": "{:.2f}", "Test WAPE (%)": "{:.1f}%"
        }), use_container_width=True, hide_index=True)
        st.caption(f"Training dates: {flic['train_start']}–{flic['train_end']}; validation: {flic['validation_start']}–{flic['validation_end']}; test: {flic['test_start']}–{flic['test_end']}. Test dates were not used to select the method.")

    st.markdown("#### Can supply be matched to available drivers and time windows?")
    foodgo_results = foodgo["results"].copy()
    strategy = st.radio("Assignment objective", foodgo_results["Policy"].tolist(), horizontal=True,
                        help="Both methods assign at most one request per volunteer, respect order quantity and capacity, and check pickup/drop-off windows plus volunteer shift time.")
    chosen_policy = foodgo_results[foodgo_results["Policy"] == strategy].iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matched pickup runs", f"{int(chosen_policy['Matched pickups'])} / {foodgo['volunteer_count']}")
    m2.metric("Matched food units", f"{int(chosen_policy['Matched food units'])}")
    m3.metric("Perishable pickups", f"{int(chosen_policy['Perishable pickups'])}")
    m4.metric("Mean distance estimate", f"{chosen_policy['Mean estimated trip km']:.1f} km")
    st.dataframe(foodgo_results.style.format({
        "Total estimated trip km": "{:.1f}", "Mean estimated trip km": "{:.1f}"
    }), use_container_width=True, hide_index=True)
    assignment = foodgo["assignments"][strategy]
    if not assignment.empty:
        point_data = pd.concat([
            assignment[["Pickup latitude", "Pickup longitude"]].rename(columns={"Pickup latitude": "lat", "Pickup longitude": "lon"}),
            assignment[["Dropoff latitude", "Dropoff longitude"]].rename(columns={"Dropoff latitude": "lat", "Dropoff longitude": "lon"}),
        ], ignore_index=True)
        st.map(point_data, size=18, color="#19775c")
        shown_assignment = assignment[["RequestID", "VolunteerID", "Quantity", "Perishable", "Vehicle capacity", "Trip distance proxy km", "Estimated pickup minute", "Estimated delivery minute", "Estimated return minute"]].rename(columns={
            "RequestID": "Request", "VolunteerID": "Volunteer", "Quantity": "Food units", "Vehicle capacity": "Vehicle cap.",
            "Trip distance proxy km": "Distance proxy (km)", "Estimated pickup minute": "Pickup estimate",
            "Estimated delivery minute": "Delivery estimate", "Estimated return minute": "Return estimate"
        })
        for time_column in ["Pickup estimate", "Delivery estimate", "Return estimate"]:
            shown_assignment[time_column] = shown_assignment[time_column].map(lambda minute: f"{int(minute) // 60:02d}:{int(minute) % 60:02d}")
        st.dataframe(shown_assignment.round(1), use_container_width=True, hide_index=True)
        st.download_button("Download assigned pickup runs", assignment.to_csv(index=False).encode("utf-8"),
                           f"foodgo_{strategy.lower().replace('-', '_')}_assignments.csv", "text/csv")
    st.caption("FoodGo orders and volunteer slots are from the Pittsburgh-area test dataset. The benchmark assumes 25 km/h and uses straight-line distance to check trip/shift timing; it excludes road detours, traffic, multi-stop routing, and live partner data.")
    st.markdown("#### What decides whether food is suitable?")
    st.info("This prototype does not let a model declare food safe. A future workflow should classify each record as unserved kitchen surplus, sealed packaged surplus, served/exposed food, or inedible scraps, then require responsible staff to assess preparation time, temperature and handling history, packaging, and local rules before any allocation.")
    st.caption("Sources: [FLIC tray leftover dataset (CC BY 4.0)](https://doi.org/10.3390/app16115465) · [FoodGo scheduling benchmark (CC BY 4.0)](https://doi.org/10.5281/zenodo.3801643) · [FSSAI surplus-food regulations](https://fssai.gov.in/upload/uploadfiles/files/Gazette_Notification_Surplus_Food_06_08_2019.pdf)")


def _redistribution_page(scenario: dict, source: str, recipient_data: pd.DataFrame):
    st.subheader("Redistribution planning")
    st.markdown('<div class="section-intro">Allocate only after the responsible staff member has assessed and approved the current surplus scenario.</div>', unsafe_allow_html=True)
    prepared = int(st.session_state.get("surplus_prepared", round(scenario["prediction"] or 300)))
    consumed = min(prepared, int(st.session_state.get("surplus_consumed", round(prepared * .9))))
    category = st.session_state.get("surplus_category", "Hot meal")
    hold = int(st.session_state.get("surplus_holding", 30))
    elapsed = int(st.session_state.get("surplus_elapsed", 45))
    token = (source, str(scenario["date"]), scenario["meal"], prepared, consumed, category, hold, elapsed)
    current_screen = assess_surplus(category, hold, elapsed)
    approved = current_screen["eligible"] and prepared > consumed and st.session_state.get("approved_surplus_scenario") == token
    st.session_state.staff_approved_current = approved
    if not approved:
        st.info("Complete the surplus screen and record staff approval in the Surplus & safety page first.")
        return
    surplus = prepared - consumed
    if surplus <= 0:
        st.warning("The approved scenario contains no surplus to allocate.")
        return
    st.success(f"Current staff-approved demo quantity: **{surplus:,} meals**. Recipient details below are simulated.")
    recipient_frame = recipient_data.rename(columns={"recipient_name": "Recipient (simulated)", "need": "Need", "capacity": "Capacity", "distance_km": "Distance (km)"})[["Recipient (simulated)", "Need", "Capacity", "Distance (km)"]]
    edited = st.data_editor(recipient_frame, hide_index=True, use_container_width=True, num_rows="dynamic", column_config={
        "Recipient (simulated)": st.column_config.TextColumn(required=True),
        "Need": st.column_config.NumberColumn(min_value=0, max_value=10000, step=5),
        "Capacity": st.column_config.NumberColumn(min_value=0, max_value=10000, step=5),
        "Distance (km)": st.column_config.NumberColumn(min_value=0, max_value=500, step=0.1),
    })
    numeric_fields = ["Need", "Capacity", "Distance (km)"]
    if edited[numeric_fields].isna().any().any() or edited["Recipient (simulated)"].astype(str).str.strip().eq("").any():
        st.error("Complete every recipient name, need, capacity and distance before allocating.")
        return
    if edited["Recipient (simulated)"].astype(str).duplicated().any():
        st.error("Recipient names must be unique in this allocation scenario.")
        return
    names = edited["Recipient (simulated)"].astype(str).tolist()
    needs = edited["Need"].astype(int).tolist()
    capacities = edited["Capacity"].astype(int).tolist()
    distances = edited["Distance (km)"].astype(float).tolist()
    optimized, solver_label = optimize_allocate(surplus, needs, capacities, distances)
    greedy = greedy_allocate(surplus, needs, capacities, distances)
    left, right = st.columns(2)
    for col, title, allocations in [(left, "Fair-share optimization", optimized), (right, "Nearest-first baseline", greedy)]:
        col.markdown(f"#### {title}")
        col.dataframe(pd.DataFrame({"Recipient": names, "Allocated": allocations, "Unmet need": [max(0, needs[i] - allocations[i]) for i in range(len(names))]}), hide_index=True, use_container_width=True)
    st.caption(solver_label + ". All recipients, needs, capacities and distances in the default scenario are simulated.")
    optimized_summary = allocation_summary(optimized, needs, distances, capacities)
    greedy_summary = allocation_summary(greedy, needs, distances, capacities)
    a, b, c, d = st.columns(4)
    a.metric("Meals recovered", f"{optimized_summary['recovered']:,}", f"{optimized_summary['recovered'] - greedy_summary['recovered']:+,} vs nearest-first")
    b.metric("Unmet recipient demand", f"{optimized_summary['unmet']:,}", f"{optimized_summary['unmet'] - greedy_summary['unmet']:+,} vs nearest-first")
    c.metric("Recovery rate", f"{100 * optimized_summary['recovered'] / max(surplus, 1):.1f}%")
    d.metric("Lowest recipient coverage", f"{100 * optimized_summary['minimum_coverage']:.1f}%", f"{100 * (optimized_summary['minimum_coverage'] - greedy_summary['minimum_coverage']):+.1f} pts vs nearest-first")
    st.caption("The fair-share method raises the least-covered recipient share first, then uses distance to break remaining allocation choices.")
    st.caption("This is an allocation comparison only. The prototype does not contact recipients, create a pickup route, or certify food safety.")


def _agent_orchestration_page(metrics: pd.DataFrame | None, details: dict | None,
                              scenario: dict, source: str, recipient_data: pd.DataFrame):
    st.subheader("End-to-end agent workflow")
    st.markdown('<div class="section-intro">Run one service scenario through demand, preparation, waste, surplus review, recipient allocation, and a final orchestration summary.</div>', unsafe_allow_html=True)
    st.markdown('<div class="notice"><strong>Prototype scope:</strong> These are transparent software components, not autonomous decision-makers. This end-to-end scenario uses the selected active dataset and simulated recipients. Staff approval is required before the allocation stage.</div>', unsafe_allow_html=True)

    if metrics is None or details is None or scenario["prediction"] is None:
        st.warning("The forecasting agent cannot run on this dataset yet. Check that it has enough distinct service dates and no duplicate date/meal rows.")
        return

    prediction = float(scenario["prediction"])
    errors = details["validation_errors"].get(scenario["model"], details["validation_errors"]["Historical average"])
    cu, co = 5.0, 2.0
    recommendation = recommend_quantity(prediction, errors, cu, co)

    st.markdown("#### 1 · Demand Forecasting Agent")
    forecast_cols = st.columns(4)
    forecast_cols[0].metric("Forecast diners", f"{prediction:,.0f}")
    forecast_cols[1].metric("Selected model", scenario["model"])
    forecast_cols[2].metric("Service", scenario["meal"])
    forecast_cols[3].metric("Input data", source)
    st.caption("This scenario forecast comes from the active service dataset. The separately reported Finland benchmark is evaluated on its own page.")

    st.markdown("#### 2 · Mess Preparation Agent")
    prep_cols = st.columns(3)
    prep_cols[0].metric("Recommended preparation", f"{recommendation['quantity']:,} meals")
    prep_cols[1].metric("Shortage / waste cost ratio", f"{cu:g} / {co:g}")
    prep_cols[2].metric("Uncertainty buffer", f"{recommendation['z'] * recommendation['sigma']:+.1f} meals")
    st.caption(f"The recommendation uses the validation error spread (σ = {recommendation['sigma']:.1f}) and a critical-ratio rule. Cost values are illustrative assumptions that require operational review.")

    st.markdown("#### 3 · Waste Monitoring and 4 · Surplus Assessment Agents")
    quantity_cols = st.columns(4)
    with quantity_cols[0]:
        prepared = st.number_input("Prepared meals", min_value=0, max_value=10000, value=int(recommendation["quantity"]), step=5, key="surplus_prepared")
    with quantity_cols[1]:
        consumed_default = min(prepared, int(round(prepared * .90)))
        consumed = st.number_input("Consumed meals", min_value=0, max_value=prepared, value=consumed_default, step=5, key="surplus_consumed")
    with quantity_cols[2]:
        category = st.selectbox("Food category", ["Hot meal", "Bakery", "Whole fruit", "Other"], key="surplus_category")
    with quantity_cols[3]:
        hold = st.number_input("Holding time (minutes)", min_value=0, max_value=720, value=30, step=5, key="surplus_holding")
    elapsed = st.number_input("Minutes since preparation", min_value=0, max_value=720, value=45, step=5, key="surplus_elapsed")

    leftover = max(0, int(prepared) - int(consumed))
    screen = assess_surplus(category, int(hold), int(elapsed))
    eligible = screen["eligible"] and leftover > 0
    waste_cols = st.columns(3)
    waste_cols[0].metric("Recorded surplus", f"{leftover:,} meals")
    waste_cols[1].metric("Screening outcome", screen["label"] if leftover else "No surplus recorded")
    waste_cols[2].metric("Staff approval", "Required" if eligible else "Not available")
    for label, passed in screen["checks"].items():
        st.write(("✅ " if passed else "⚠️ ") + label)
    st.caption(screen["note"])

    token = (source, str(scenario["date"]), scenario["meal"], int(prepared), int(consumed), category, int(hold), int(elapsed))
    if st.button("Record staff approval for this scenario", type="primary", disabled=not eligible, key="orchestration_staff_approval"):
        st.session_state.approved_surplus_scenario = token
    approved = eligible and st.session_state.get("approved_surplus_scenario") == token
    st.session_state.staff_approved_current = approved

    st.markdown("#### 5 · Organization Supply Agent")
    if not approved:
        st.info("Waiting for staff approval of this exact surplus scenario. Allocation remains paused until approval is recorded.")
        allocation_status = "Waiting for staff approval"
    else:
        needs = recipient_data["need"].astype(int).tolist()
        capacities = recipient_data["capacity"].astype(int).tolist()
        distances = recipient_data["distance_km"].astype(float).tolist()
        optimized, solver_label = optimize_allocate(leftover, needs, capacities, distances)
        greedy = greedy_allocate(leftover, needs, capacities, distances)
        allocation_frame = pd.DataFrame({
            "Simulated organization": recipient_data["recipient_name"].astype(str).tolist(),
            "Need": needs,
            "Capacity": capacities,
            "Distance (km)": distances,
            "Optimized allocation": optimized,
            "Nearest-first allocation": greedy,
        })
        st.dataframe(allocation_frame, hide_index=True, use_container_width=True)
        optimized_summary = allocation_summary(optimized, needs, distances, capacities)
        greedy_summary = allocation_summary(greedy, needs, distances, capacities)
        alloc_cols = st.columns(4)
        alloc_cols[0].metric("Meals allocated", f"{optimized_summary['recovered']:,}", f"{optimized_summary['recovered'] - greedy_summary['recovered']:+,} vs nearest-first")
        alloc_cols[1].metric("Unmet need", f"{optimized_summary['unmet']:,}", f"{optimized_summary['unmet'] - greedy_summary['unmet']:+,} vs nearest-first")
        alloc_cols[2].metric("Surplus recovered", f"{100 * optimized_summary['recovered'] / max(leftover, 1):.1f}%")
        alloc_cols[3].metric("Lowest recipient coverage", f"{100 * optimized_summary['minimum_coverage']:.1f}%", f"{100 * (optimized_summary['minimum_coverage'] - greedy_summary['minimum_coverage']):+.1f} pts vs nearest-first")
        st.caption(f"{solver_label}. The optimizer maximizes the least-covered share of recipient capacity, then minimizes distance. Recipient names, needs, capacities, and distances are simulated; no organization is contacted and no delivery is dispatched.")
        allocation_status = "Allocation comparison completed on simulated recipient data"

    st.markdown("#### 6 · Orchestration Agent: combined recommendation")
    run_summary = pd.DataFrame([
        {"Stage": "Demand forecast", "Output": f"{prediction:.0f} expected diners · {scenario['model']}", "Status": "Ready"},
        {"Stage": "Kitchen preparation", "Output": f"Prepare about {recommendation['quantity']:,} meals", "Status": "Recommendation"},
        {"Stage": "Waste monitoring", "Output": f"{leftover:,} surplus meals recorded", "Status": "Scenario input"},
        {"Stage": "Surplus assessment", "Output": screen["label"] if leftover else "No surplus recorded", "Status": "Staff review required" if eligible else "Not eligible under demo rules"},
        {"Stage": "Organization supply", "Output": allocation_status, "Status": "Simulated" if approved else "Approval gated"},
    ])
    st.dataframe(run_summary, hide_index=True, use_container_width=True)
    if approved:
        st.success(f"Combined scenario: forecast {prediction:.0f} diners, recommend preparing {recommendation['quantity']:,} meals, and compare allocation of {leftover:,} staff-approved surplus meals across simulated organizations.")
    else:
        st.info(f"Combined scenario: forecast {prediction:.0f} diners and recommend preparing {recommendation['quantity']:,} meals. The surplus stage is {screen['label'] if leftover else 'waiting for a surplus record'}; the orchestration agent will not continue to allocation without staff approval.")
    st.caption("This is a scenario demonstration. It does not show measured waste reduction, certify food safety, or represent a live supply network.")
    export_rows = [
        {"Section": "Scenario", "Metric": "Data source", "Value": source, "Status": "Provenance label"},
        {"Section": "Scenario", "Metric": "Service", "Value": f"{scenario['date']} · {scenario['meal']}", "Status": "Scenario input"},
        {"Section": "Demand forecast", "Metric": "Forecast diners", "Value": round(prediction, 2), "Status": scenario["model"]},
        {"Section": "Preparation", "Metric": "Recommended meals", "Value": recommendation["quantity"], "Status": "Illustrative cost assumptions"},
        {"Section": "Waste monitoring", "Metric": "Prepared / consumed / surplus", "Value": f"{prepared} / {consumed} / {leftover}", "Status": "Scenario inputs"},
        {"Section": "Surplus assessment", "Metric": "Screening", "Value": screen["label"], "Status": "Staff approval recorded" if approved else "Awaiting staff approval"},
    ]
    if approved:
        for row in allocation_frame.itertuples(index=False):
            export_rows.append({"Section": "Organization supply", "Metric": row[0],
                                "Value": f"fair-share={row[4]}, nearest-first={row[5]}", "Status": "Simulated recipient"})
        export_rows.extend([
            {"Section": "Organization supply", "Metric": "Meals allocated", "Value": optimized_summary["recovered"], "Status": solver_label},
            {"Section": "Organization supply", "Metric": "Lowest recipient coverage", "Value": round(optimized_summary["minimum_coverage"], 4), "Status": "Fair-share allocation"},
        ])
    export = pd.DataFrame(export_rows)
    st.download_button("Download this workflow run", export.to_csv(index=False).encode("utf-8"),
                       f"agent_workflow_{scenario['date']}_{scenario['meal']}.csv", "text/csv")


def _data_page(data: pd.DataFrame, quality: dict, source: str):
    st.subheader("Data quality & records")
    st.markdown('<div class="section-intro">Review coverage and key checks before using forecasts. The demo data is generated and labelled; uploaded data retains an unverified-source label.</div>', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{quality['rows']:,}")
    b.metric("Missing required cells", f"{quality['missing_cells']:,}")
    c.metric("Duplicate date/meal rows", f"{quality['duplicate_services']:,}")
    d.metric("Distinct meal periods", f"{quality['meal_periods']}")
    st.markdown("#### Dataset contract")
    st.code("date, meal_period, menu_category, expected_attendance, demand, prepared_qty, consumed_qty, leftover_qty, is_weekend, is_holiday, is_exam_day, temperature, rainfall", language="text")
    st.caption("Quantity checks enforce non-negative values, consumed quantity no greater than prepared quantity, and leftover = prepared − consumed. Additional columns are preserved.")
    if quality["duplicate_services"]:
        st.warning("More than one row exists for a date and meal period. Review duplicates before drawing conclusions.")
    prepared_consumed = pd.DataFrame({"Measure": ["Prepared", "Consumed", "Leftover"], "Meals": [quality["total_prepared"], quality["total_consumed"], quality["total_leftover"]]})
    st.dataframe(prepared_consumed, hide_index=True, use_container_width=True)
    meals = sorted(data["meal_period"].unique())
    chosen = st.multiselect("Filter meal periods", meals, default=meals)
    st.dataframe(data[data["meal_period"].isin(chosen)].tail(1000), use_container_width=True, hide_index=True)
    st.download_button("Download active dataset", data.to_csv(index=False).encode("utf-8"), "mess_service_dataset.csv", "text/csv", type="primary")
    st.caption(f"Active dataset: {source}. No Galgotias records are embedded. The Finland public benchmark appears on its own results page and must not be described as local institutional data.")


def render_dashboard():
    st.set_page_config(page_title="MessWise · Food operations", page_icon="🌿", layout="wide", initial_sidebar_state="expanded")
    _styles()
    data, source, page = _dataset_from_sidebar()
    quality = dataset_quality(data)
    recipient_data = load_recipient_scenario(RECIPIENT_PATH)
    metrics, details = None, None
    if page not in {"Public benchmark results", "Public food & routing evidence"} and quality["duplicate_services"] == 0 and data["date"].nunique() >= 30:
        try:
            metrics, details = _forecast(data)
        except Exception as exc:
            st.error(f"Model comparison could not run on this dataset: {exc}")
    st.session_state.forecast_details = details
    scenario = _scenario_controls(data, metrics)
    headers = {
        "Overview": ("A calmer, lower-waste kitchen", "Plan meals with demand signals, then assess and route unavoidable surplus through a human-reviewed workflow."),
        "Demand forecast": ("See demand before service", "Compare time-aware baselines and models, then explore a service scenario with editable conditions."),
        "Kitchen plan": ("Prepare with a visible trade-off", "Translate the forecast and shortage-versus-waste costs into an explainable quantity."),
        "Surplus & safety": ("Keep people in the safety loop", "Record service quantities, review the assessment rules and require staff approval before redistribution."),
        "Redistribution": ("Match surplus to local need", "Compare an allocation model with a nearest-first baseline using editable simulated recipients."),
        "Public benchmark results": ("Results from observed dining data", "Three trained models on a public measured dataset, selected on validation and evaluated on an untouched chronological test."),
        "Public food & routing evidence": ("Measure leftovers and plan pickups", "Two additional public benchmarks show measured tray leftovers and pickup scheduling under capacity and time-window constraints."),
        "Data & quality": ("Know what the numbers represent", "Inspect provenance, coverage, quantity checks and every active service record."),
        "Agent orchestration": ("See the agents work together", "Run one service scenario through the forecasting, preparation, waste, surplus, and organization-supply components."),
    }
    title, subtitle = headers[page]
    header_source = "PUBLIC MEASURED BENCHMARKS · ITALY + US TEST DATA" if page == "Public food & routing evidence" else "PUBLIC MEASURED BENCHMARK · FINLAND" if page == "Public benchmark results" else source
    _header(header_source, title, subtitle)
    if quality["duplicate_services"]:
        st.warning(f"This dataset has {quality['duplicate_services']} repeated date/meal service rows. Forecasting is paused until those records are reviewed.")
    if page == "Overview":
        _overview(data, quality, scenario)
    elif page == "Demand forecast":
        _forecast_page(data, metrics, details, scenario)
    elif page == "Kitchen plan":
        _kitchen_page(data, metrics, details, scenario, source)
    elif page == "Public benchmark results":
        _public_results_page()
    elif page == "Public food & routing evidence":
        _public_resource_page()
    elif page == "Surplus & safety":
        _surplus_page(data, scenario, source)
    elif page == "Redistribution":
        _redistribution_page(scenario, source, recipient_data)
    elif page == "Agent orchestration":
        _agent_orchestration_page(metrics, details, scenario, source, recipient_data)
    elif page == "Data & quality":
        _data_page(data, quality, source)
