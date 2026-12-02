"""Reproducible external benchmark on a cited, measured school food-waste dataset."""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
SOURCE_XLSX = ROOT / "data" / "finland_school_food_waste_2024_2025.xlsx"
CLEAN_CSV = ROOT / "data" / "finland_school_food_waste_clean.csv"
RESULTS_CSV = ROOT / "data" / "finland_benchmark_results.csv"
PREDICTIONS_CSV = ROOT / "data" / "finland_benchmark_test_predictions.csv"
REPORT_MD = ROOT / "reports" / "finland_public_benchmark_results.md"

TARGETS = {
    "DINERS": {"label": "Diners per school day", "unit": "people"},
    "PW_g_per_diner": {"label": "Plate waste per diner", "unit": "g per diner"},
    "KSW_kg": {"label": "Kitchen and serving waste", "unit": "kg"},
}
CATEGORICAL = ["MENU", "weekday", "month"]
NUMERIC = ["service_index"]
FEATURES = CATEGORICAL + NUMERIC
TRAINING_MODELS = ("Linear regression", "Random forest", "XGBoost")


def load_finland_data() -> pd.DataFrame:
    """Normalize the original workbook; never manufacture or impute targets."""
    if not SOURCE_XLSX.exists():
        raise FileNotFoundError(f"Public dataset workbook is missing: {SOURCE_XLSX}")
    raw = pd.read_excel(SOURCE_XLSX, sheet_name=0)
    raw.columns = [str(column).strip() for column in raw.columns]
    data = raw.rename(columns={
        "DATE": "date", "MENU": "MENU", "DINERS": "DINERS",
        "PW/g/diner": "PW_g_per_diner", "KSW kg": "KSW_kg",
        "PW kg": "PW_kg", "PW g": "PW_g", "KSW/g/diner": "KSW_g_per_diner",
    })
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    for name in ["MENU", "DINERS", "PW_g_per_diner", "KSW_kg", "PW_kg", "PW_g", "KSW_g_per_diner"]:
        if name in data:
            data[name] = pd.to_numeric(data[name], errors="coerce")
    data = data.dropna(subset=["date", "MENU", "DINERS", "PW_g_per_diner"]).sort_values("date").reset_index(drop=True)
    data["MENU"] = data["MENU"].astype(int).astype(str)
    data["weekday"] = data["date"].dt.day_name()
    data["month"] = data["date"].dt.month.astype(str)
    data["service_index"] = np.arange(len(data), dtype=float)
    data["dataset_label"] = "MEASURED PUBLIC OBSERVATIONS — FINLAND SECONDARY SCHOOL"
    data["dataset_source"] = "https://doi.org/10.5281/zenodo.20825233"
    return data


def _metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denominator = np.abs(actual) + np.abs(predicted)
    smape = np.mean(np.divide(200 * np.abs(actual - predicted), denominator,
                              out=np.zeros_like(denominator), where=denominator != 0))
    return {"MAE": float(mean_absolute_error(actual, predicted)),
            "RMSE": float(mean_squared_error(actual, predicted) ** .5),
            "sMAPE (%)": float(smape)}


def _make_models():
    def transform():
        return ColumnTransformer([
            ("known_schedule", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("time_index", "passthrough", NUMERIC),
        ])
    return {
        "Linear regression": make_pipeline(transform(), LinearRegression()),
        "Random forest": make_pipeline(transform(), RandomForestRegressor(
            n_estimators=250, min_samples_leaf=4, max_features=.9,
            random_state=42, n_jobs=1)),
        "XGBoost": make_pipeline(transform(), XGBRegressor(
            n_estimators=140, max_depth=2, learning_rate=.04, min_child_weight=4,
            subsample=.9, colsample_bytree=.9, reg_lambda=2,
            objective="reg:squarederror", random_state=42, n_jobs=1, verbosity=0)),
    }


def run_benchmark(data: pd.DataFrame | None = None):
    """Train three models, choose by validation MAE, and report a later test period."""
    data = load_finland_data() if data is None else data.copy()
    dates = np.sort(data["date"].unique())
    if len(dates) < 60:
        raise ValueError("At least 60 distinct school days are required for this chronological experiment.")
    train_end = int(len(dates) * .70)
    validation_end = int(len(dates) * .85)
    train_dates = dates[:train_end]
    validation_dates = dates[train_end:validation_end]
    test_dates = dates[validation_end:]
    train = data[data["date"].isin(train_dates)].copy()
    validation = data[data["date"].isin(validation_dates)].copy()
    test = data[data["date"].isin(test_dates)].copy()
    fit = pd.concat([train, validation], ignore_index=True)
    result_rows, prediction_rows = [], []
    selected_by_target = {}
    target_observations = {}

    for target, metadata in TARGETS.items():
        train_target = train.dropna(subset=[target]).copy()
        validation_target = validation.dropna(subset=[target]).copy()
        fit_target = pd.concat([train_target, validation_target], ignore_index=True)
        test_target = test.dropna(subset=[target]).copy()
        if train_target.empty or validation_target.empty or test_target.empty:
            raise ValueError(f"Target '{target}' needs labeled records in every chronological partition.")
        target_observations[target] = {
            "train": len(train_target), "validation": len(validation_target), "test": len(test_target),
        }
        y_train = train_target[target].to_numpy()
        y_validation = validation_target[target].to_numpy()
        y_fit, y_test = fit_target[target].to_numpy(), test_target[target].to_numpy()
        predictions = {}
        validation_scores = {}
        train_mean = float(np.mean(y_train))
        recent_mean = float(np.mean(y_train[-min(7, len(y_train)):]))
        predictions["Historical mean baseline"] = np.full(len(test_target), train_mean)
        validation_scores["Historical mean baseline"] = _metrics(y_validation, np.full(len(validation_target), train_mean))
        predictions["Last-7-service mean baseline"] = np.full(len(test_target), recent_mean)
        validation_scores["Last-7-service mean baseline"] = _metrics(y_validation, np.full(len(validation_target), recent_mean))
        fit_times = {"Historical mean baseline": 0.0, "Last-7-service mean baseline": 0.0}

        for name, model in _make_models().items():
            start = perf_counter()
            model.fit(train_target[FEATURES], y_train)
            validation_prediction = np.maximum(0, model.predict(validation_target[FEATURES]))
            validation_scores[name] = _metrics(y_validation, validation_prediction)
            # The final model sees train + validation only. The test period remains untouched.
            model.fit(fit_target[FEATURES], y_fit)
            predictions[name] = np.maximum(0, model.predict(test_target[FEATURES]))
            fit_times[name] = perf_counter() - start

        selected = min(TRAINING_MODELS, key=lambda name: validation_scores[name]["MAE"])
        selected_by_target[target] = selected
        for name, predicted in predictions.items():
            test_scores = _metrics(y_test, predicted)
            result_rows.append({
                "Target": target, "Target label": metadata["label"], "Unit": metadata["unit"],
                "Model": name, "Selected by validation": name == selected,
                "Validation MAE": validation_scores[name]["MAE"],
                "Validation RMSE": validation_scores[name]["RMSE"],
                "Validation sMAPE (%)": validation_scores[name]["sMAPE (%)"],
                "Test MAE": test_scores["MAE"], "Test RMSE": test_scores["RMSE"],
                "Test sMAPE (%)": test_scores["sMAPE (%)"],
                "Fit time (s)": fit_times[name], "Test observations": len(test_target),
            })
            for row, actual, forecast in zip(test_target.itertuples(index=False), y_test, predicted):
                prediction_rows.append({
                    "date": row.date, "Target": target, "Target label": metadata["label"],
                    "Model": name, "Selected by validation": name == selected,
                    "Actual": float(actual), "Predicted": float(forecast), "Unit": metadata["unit"],
                })

    results = pd.DataFrame(result_rows)
    predictions = pd.DataFrame(prediction_rows)
    split = {"train_start": str(train["date"].min().date()), "train_end": str(train["date"].max().date()),
             "validation_start": str(validation["date"].min().date()), "validation_end": str(validation["date"].max().date()),
             "test_start": str(test["date"].min().date()), "test_end": str(test["date"].max().date()),
             "n_train": len(train), "n_validation": len(validation), "n_test": len(test)}
    return {"data": data, "results": results, "predictions": predictions,
            "selected_by_target": selected_by_target, "split": split,
            "target_observations": target_observations}


def save_benchmark_artifacts(result=None):
    result = run_benchmark() if result is None else result
    CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    result["data"].to_csv(CLEAN_CSV, index=False)
    result["results"].to_csv(RESULTS_CSV, index=False)
    result["predictions"].to_csv(PREDICTIONS_CSV, index=False)
    _write_report(result)
    return result


def _write_report(result):
    results, split = result["results"], result["split"]
    target_observations = result["target_observations"]
    lines = [
        "# Public measured-data benchmark — result notes",
        "",
        "> This is an external benchmark on one Finnish secondary school. It is not Galgotias University data and cannot establish local performance.",
        "",
        "## Dataset and attribution",
        "",
        "Kuusisto, A., Latva, J., & Wilén, E. (2026). *Food waste dataset: secondary school in Finland 2024–2025*. Zenodo. https://doi.org/10.5281/zenodo.20825233. CC BY 4.0.",
        "",
        "The source workbook contains 155 school-day records dated 2024-08-08 through 2025-04-11. Targets are diner count (`DINERS`), plate waste per diner (`PW/g/diner`), and kitchen/serving waste (`KSW kg`). The diner-count and plate-waste-per-diner columns are complete. One KSW value is missing in the training period; it is excluded from that target's training only, with no imputation. Validation and test KSW labels are complete.",
        "",
        "## Experimental method",
        "",
        f"Rows were ordered by service date and split chronologically: training {split['n_train']} records ({split['train_start']}–{split['train_end']}), validation {split['n_validation']} ({split['validation_start']}–{split['validation_end']}), and final test {split['n_test']} ({split['test_start']}–{split['test_end']}). No random split was used.",
        "",
        "Three regressors were trained: ordinary linear regression, random forest, and XGBoost. Historical-mean and last-seven-service-mean baselines were also reported. Features were limited to the known menu-cycle ID, weekday, month, and service order. No weather, holiday, attendance, or exam variables were invented. The model with the lowest validation MAE was selected per target; selected models were refit on training plus validation before final test scoring. The test set was not used for model selection. For each target, only rows with a measured label in that target were used.",
        "",
        "Target-specific labeled observation counts (training / validation / test): " + "; ".join(f"{TARGETS[target]['label']}: {counts['train']} / {counts['validation']} / {counts['test']}" for target, counts in target_observations.items()) + ".",
        "",
        "## Results",
        "",
        "| Target | Model | Selected on validation | Validation MAE | Test MAE | Test RMSE | Test sMAPE (%) |",
        "|---|---|:---:|---:|---:|---:|---:|",
    ]
    for row in results.itertuples(index=False):
        lines.append(f"| {row.Target} | {row.Model} | {'Yes' if row._4 else 'No'} | {row._5:.2f} | {row._8:.2f} {row.Unit} | {row._9:.2f} {row.Unit} | {row._10:.2f} |")
    lines += ["", "## Findings to phrase cautiously", ""]
    for target, label in TARGETS.items():
        target_rows = results[results["Target"] == target]
        chosen_name = result["selected_by_target"][target]
        chosen = target_rows[target_rows["Model"] == chosen_name].iloc[0]
        baseline = target_rows[target_rows["Model"] == "Last-7-service mean baseline"].iloc[0]
        best_test = target_rows.loc[target_rows["Test MAE"].idxmin()]
        change = (float(baseline["Test MAE"]) - float(chosen["Test MAE"])) / float(baseline["Test MAE"]) * 100
        comparison = f"{abs(change):.1f}% lower error" if change >= 0 else f"{abs(change):.1f}% higher error"
        lines.append(f"- **{label['label']}:** {chosen_name} was selected by validation MAE ({chosen['Validation MAE']:.2f}). On the final test period, its MAE was {chosen['Test MAE']:.2f} {label['unit']} versus {baseline['Test MAE']:.2f} for the last-seven-service baseline ({comparison}). The lowest test MAE belonged to {best_test['Model']} ({best_test['Test MAE']:.2f}); this test-only ranking is not used to select the model.")
    lines += [
        "",
        "## Draft discussion paragraph",
        "",
        "On this public Finnish secondary-school dataset, validation-based model selection selected different regressors for diner count, plate waste per diner, and kitchen/serving waste. The selected diner-count and plate-waste models had lower test MAE than the last-seven-service baseline, while the selected kitchen/serving-waste model had higher test MAE than that baseline. The lowest test MAE did not always belong to the validation-selected model. These differences illustrate uncertainty on a short series. The benchmark is limited to 24 chronological test observations from one school and includes the dataset's intervention period in the final segment. It supports only dataset-specific forecasting findings; it does not establish system-wide waste reduction or redistribution performance.",
        "",
        "## Limitations and reproducibility",
        "",
        "The sample is short (155 observations), single-site, and includes a late intervention period: the dataset description identifies the last 20 days as intervention observations, all of which fall in this experiment's test interval. Menu and calendar features are limited; institutional attendance, weather, exam calendars, preparation quantities, and redistribution outcomes are unavailable. The three models use fixed, predeclared settings rather than broad hyperparameter search. Treat this as an external preliminary benchmark, not the project's final local evaluation.",
        "",
        "Reproduce with `python src\\public_benchmark.py`. Outputs: `data/finland_school_food_waste_clean.csv`, `data/finland_benchmark_results.csv`, and `data/finland_benchmark_test_predictions.csv`.",
    ]
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    output = save_benchmark_artifacts()
    print("Chronological split:", output["split"])
    print(output["results"].round(3).to_string(index=False))
    print("Selected by validation:", output["selected_by_target"])
    print("Saved results:", RESULTS_CSV)
