"""Reproducible food-leftover and redistribution scheduling benchmarks.

Both sources are public research/test datasets, not live donor or beneficiary
feeds. The FLIC mass calibration is measurement-only; it never labels food
safe or suitable for donation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
FLIC_DIR = ROOT / "data" / "external" / "flic"
FOODGO_DIR = ROOT / "data" / "external" / "foodgo"
REPORT = ROOT / "reports" / "public_food_leftover_and_logistics_results.md"
FLIC_RESULTS = FLIC_DIR / "FLIC_mass_model_results.csv"
FLIC_COURSE_RESULTS = FLIC_DIR / "FLIC_course_leftovers.csv"
FOODGO_RESULTS = FOODGO_DIR / "foodgo_assignment_comparison.csv"

COURSES = {
    "First course": ("First_full_grams", "First_left_grams", "First_full_pixels", "First_left_pixels"),
    "Second course": ("Second_gull_grams", "Second_left_grams", "Second_gull_pixels", "Second_left_pixels"),
    "Side dish": ("Side_full_grams", "Side_left_grams", "Side_full_pixels", "Side_left_pixels"),
    "Bread": ("Bread_full_grams", "Bread_left_grams", "Bread_full_pixels", "Bread_left_pixels"),
}


def _flic_long():
    source = pd.read_csv(FLIC_DIR / "FLIC_grams.csv", parse_dates=["Date"])
    frames = []
    for course, (served_g, leftover_g, served_px, leftover_px) in COURSES.items():
        frames.append(pd.DataFrame({
            "Date": source["Date"], "Course": course,
            "served_grams": pd.to_numeric(source[served_g], errors="coerce"),
            "leftover_grams": pd.to_numeric(source[leftover_g], errors="coerce"),
            "served_pixels": pd.to_numeric(source[served_px], errors="coerce"),
            "leftover_pixels": pd.to_numeric(source[leftover_px], errors="coerce"),
        }))
    return pd.concat(frames, ignore_index=True).dropna().sort_values(["Date", "Course"]).reset_index(drop=True)


def _fit_pixel_calibration(frame, kind):
    """Fit non-negative grams-per-pixel slopes with no intercept."""
    if kind == "zero baseline":
        return {}
    if kind == "pooled pixel calibration":
        denom = float(np.square(frame["leftover_pixels"]).sum())
        return {"*": float((frame["leftover_pixels"] * frame["leftover_grams"]).sum() / denom) if denom else 0.0}
    slopes = {}
    for course, group in frame.groupby("Course"):
        denom = float(np.square(group["leftover_pixels"]).sum())
        slopes[course] = float((group["leftover_pixels"] * group["leftover_grams"]).sum() / denom) if denom else 0.0
    return slopes


def _predict_pixel_calibration(frame, kind, slopes):
    if kind == "zero baseline":
        return np.zeros(len(frame), dtype=float)
    if kind == "pooled pixel calibration":
        return np.maximum(0, frame["leftover_pixels"].to_numpy(dtype=float) * slopes["*"])
    return np.maximum(0, np.array([
        px * slopes.get(course, 0.0)
        for px, course in zip(frame["leftover_pixels"], frame["Course"])
    ]))


def _score(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    total = float(actual.sum())
    return {
        "MAE (g per course item)": float(mean_absolute_error(actual, predicted)),
        "RMSE (g per course item)": float(mean_squared_error(actual, predicted) ** 0.5),
        "WAPE (%)": float(np.abs(actual - predicted).sum() / total * 100) if total else 0.0,
        "R2": float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan"),
    }


def run_flic_benchmark():
    data = _flic_long()
    days = np.array(sorted(data["Date"].drop_duplicates()))
    train_end = int(len(days) * 0.70)
    val_end = int(len(days) * 0.85)
    train_days, val_days, test_days = days[:train_end], days[train_end:val_end], days[val_end:]
    train = data[data["Date"].isin(train_days)]
    validation = data[data["Date"].isin(val_days)]
    fit = data[data["Date"].isin(np.concatenate([train_days, val_days]))]
    test = data[data["Date"].isin(test_days)]
    methods = ["zero baseline", "pooled pixel calibration", "course-specific pixel calibration"]
    val_scores = {}
    for method in methods:
        slopes = _fit_pixel_calibration(train, method)
        val_scores[method] = _score(validation["leftover_grams"], _predict_pixel_calibration(validation, method, slopes))
    selected = min(methods, key=lambda method: val_scores[method]["MAE (g per course item)"])
    slopes = _fit_pixel_calibration(fit, selected)
    prediction = _predict_pixel_calibration(test, selected, slopes)
    result_rows = []
    for method in methods:
        method_slopes = _fit_pixel_calibration(fit, method)
        row = {"Method": method, "Selected by validation": method == selected,
               "Validation days": len(val_days), "Test days": len(test_days)}
        row.update({f"Validation {key}": value for key, value in val_scores[method].items()})
        row.update({f"Test {key}": value for key, value in _score(test["leftover_grams"], _predict_pixel_calibration(test, method, method_slopes)).items()})
        result_rows.append(row)
    test = test.copy()
    test["predicted_leftover_grams"] = prediction
    test["method"] = selected
    course_rows = data.groupby("Course", as_index=False).agg(
        course_items=("leftover_grams", "size"),
        served_mass_g=("served_grams", "sum"),
        measured_leftover_g=("leftover_grams", "sum"),
        mean_leftover_g_per_item=("leftover_grams", "mean"),
        items_with_leftovers=("leftover_grams", lambda values: int((values > 0).sum())),
    )
    course_rows["leftover_share_of_served_pct"] = course_rows["measured_leftover_g"] / course_rows["served_mass_g"] * 100
    return {
        "source_rows": len(pd.read_csv(FLIC_DIR / "FLIC_grams.csv")),
        "tray_days": len(days),
        "train_days": len(train_days), "validation_days": len(val_days), "test_days": len(test_days),
        "train_start": pd.Timestamp(train_days[0]).date(), "train_end": pd.Timestamp(train_days[-1]).date(),
        "validation_start": pd.Timestamp(val_days[0]).date(), "validation_end": pd.Timestamp(val_days[-1]).date(),
        "test_start": pd.Timestamp(test_days[0]).date(), "test_end": pd.Timestamp(test_days[-1]).date(),
        "selected": selected, "results": pd.DataFrame(result_rows),
        "course_results": course_rows, "test_predictions": test,
    }


def _minutes(hhmm):
    value = int(hhmm)
    return (value // 100) * 60 + (value % 100)


def _haversine(lat1, lon1, lat2, lon2):
    radius_km = 6371.0088
    lat1, lon1, lat2, lon2 = np.radians([lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return float(2 * radius_km * np.arcsin(np.sqrt(a)))


def _foodgo_candidates(speed_kmh=25.0):
    orders = pd.read_csv(FOODGO_DIR / "foodgo-orders.csv")
    volunteers = pd.read_csv(FOODGO_DIR / "foodgo-volunteers.csv")
    eligible = np.zeros((len(volunteers), len(orders)), dtype=bool)
    km = np.full(eligible.shape, np.inf)
    details = {}
    for vi, volunteer in volunteers.iterrows():
        windows = json.loads(volunteer["Availability"])
        for window_index, (start_hhmm, end_hhmm) in enumerate(windows):
            shift_start, shift_end = _minutes(start_hhmm), _minutes(end_hhmm)
            for oi, order in orders.iterrows():
                quantity = int(order["Quantity"])
                if quantity > int(volunteer["Capacity"]):
                    continue
                p_et, p_lt = _minutes(order["P-ET"]), _minutes(order["P-LT"])
                d_et, d_lt = _minutes(order["D-ET"]), _minutes(order["D-LT"])
                start_to_pickup = _haversine(volunteer["S-Lat"], volunteer["S-Lon"], order["P-Lat"], order["P-Lon"])
                pickup_to_drop = _haversine(order["P-Lat"], order["P-Lon"], order["D-Lat"], order["D-Lon"])
                drop_to_end = _haversine(order["D-Lat"], order["D-Lon"], volunteer["E-Lat"], volunteer["E-Lon"])
                pickup_time = max(p_et, shift_start + start_to_pickup / speed_kmh * 60)
                delivery_time = max(d_et, pickup_time + pickup_to_drop / speed_kmh * 60)
                return_time = delivery_time + drop_to_end / speed_kmh * 60
                if pickup_time <= p_lt and delivery_time <= d_lt and return_time <= shift_end:
                    if not eligible[vi, oi]:
                        eligible[vi, oi] = True
                        km[vi, oi] = start_to_pickup + pickup_to_drop + drop_to_end
                        details[(vi, oi)] = {"availability_window": window_index, "pickup_minute": pickup_time,
                                             "delivery_minute": delivery_time, "return_minute": return_time}
    return orders, volunteers, eligible, km, details


def _assign_foodgo(priority_perishable: bool):
    orders, volunteers, eligible, km, feasibility = _foodgo_candidates()
    n_v, n_o = eligible.shape
    # Each volunteer is assigned at most one pickup-delivery run in this
    # simplified one-shift experiment. Dummy columns allow an unused driver.
    cost = np.full((n_v, n_o + n_v), 1e7, dtype=float)
    cost[:, n_o:] = 1e6
    for vi in range(n_v):
        for oi in np.flatnonzero(eligible[vi]):
            order = orders.iloc[oi]
            score = km[vi, oi]
            if priority_perishable and bool(order["Perishable"]):
                score -= 1000
            score -= float(order["Quantity"]) * 0.001
            cost[vi, oi] = score
    rows, cols = linear_sum_assignment(cost)
    assignments = []
    for vi, oi in zip(rows, cols):
        if oi >= n_o or not eligible[vi, oi]:
            continue
        order, volunteer = orders.iloc[oi], volunteers.iloc[vi]
        assignments.append({
            "RequestID": int(order["RequestID"]), "VolunteerID": int(volunteer["VolunteerID"]),
            "Quantity": int(order["Quantity"]), "Perishable": bool(order["Perishable"]),
            "Trip distance proxy km": km[vi, oi], "Vehicle capacity": int(volunteer["Capacity"]),
            "Pickup latitude": float(order["P-Lat"]), "Pickup longitude": float(order["P-Lon"]),
            "Dropoff latitude": float(order["D-Lat"]), "Dropoff longitude": float(order["D-Lon"]),
            "Volunteer start latitude": float(volunteer["S-Lat"]), "Volunteer start longitude": float(volunteer["S-Lon"]),
            "Volunteer end latitude": float(volunteer["E-Lat"]), "Volunteer end longitude": float(volunteer["E-Lon"]),
            "Estimated pickup minute": feasibility[(vi, oi)]["pickup_minute"],
            "Estimated delivery minute": feasibility[(vi, oi)]["delivery_minute"],
            "Estimated return minute": feasibility[(vi, oi)]["return_minute"],
        })
    return pd.DataFrame(assignments), orders, volunteers, eligible


def run_foodgo_benchmark():
    distance, orders, volunteers, eligible = _assign_foodgo(priority_perishable=False)
    perish, _, _, _ = _assign_foodgo(priority_perishable=True)
    rows = []
    for name, assignments in [("Distance-first", distance), ("Perishable-first", perish)]:
        rows.append({
            "Policy": name,
            "Matched pickups": len(assignments),
            "Matched food units": int(assignments["Quantity"].sum()) if len(assignments) else 0,
            "Perishable pickups": int(assignments["Perishable"].sum()) if len(assignments) else 0,
            "Perishable food units": int(assignments.loc[assignments["Perishable"], "Quantity"].sum()) if len(assignments) else 0,
            "Total estimated trip km": float(assignments["Trip distance proxy km"].sum()) if len(assignments) else 0.0,
            "Mean estimated trip km": float(assignments["Trip distance proxy km"].mean()) if len(assignments) else 0.0,
        })
    return {
        "order_count": len(orders), "volunteer_count": len(volunteers),
        "perishable_order_count": int(orders["Perishable"].sum()),
        "total_units": int(orders["Quantity"].sum()),
        "total_vehicle_capacity": int(volunteers["Capacity"].sum()),
        "feasible_pairs": int(eligible.sum()),
        "results": pd.DataFrame(rows), "assignments": {"Distance-first": distance, "Perishable-first": perish},
    }


def save_resource_benchmarks():
    flic, foodgo = run_flic_benchmark(), run_foodgo_benchmark()
    FLIC_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    flic["results"].to_csv(FLIC_RESULTS, index=False)
    flic["course_results"].to_csv(FLIC_COURSE_RESULTS, index=False)
    foodgo["results"].to_csv(FOODGO_RESULTS, index=False)
    for policy, assignments in foodgo["assignments"].items():
        assignments.to_csv(FOODGO_DIR / f"{policy.lower().replace('-', '_')}_assignments.csv", index=False)
    f_rows = "\n".join(
        f"| {r['Method']} | {'Yes' if r['Selected by validation'] else 'No'} | {r['Test MAE (g per course item)']:.2f} | {r['Test RMSE (g per course item)']:.2f} | {r['Test WAPE (%)']:.1f}% |"
        for _, r in flic["results"].iterrows()
    )
    c_rows = "\n".join(
        f"| {r.Course} | {r.measured_leftover_g:.0f} | {r.served_mass_g:.0f} | {r.leftover_share_of_served_pct:.1f}% | {r.mean_leftover_g_per_item:.1f} |"
        for r in flic["course_results"].itertuples(index=False)
    )
    g_rows = "\n".join(
        f"| {r['Policy']} | {r['Matched pickups']} | {r['Matched food units']} | {r['Perishable pickups']} | {r['Perishable food units']} | {r['Total estimated trip km']:.1f} | {r['Mean estimated trip km']:.1f} |"
        for _, r in foodgo["results"].iterrows()
    )
    selected = flic["results"].loc[flic["results"]["Selected by validation"]].iloc[0]
    report = f"""# Public food-leftover and redistribution benchmarks

> **Scope:** These are reproducible public-dataset experiments, not live MessWise operations. FLIC measures food left on diners' trays; it does not identify safe kitchen surplus. FoodGo is a scheduling test dataset, not a live order feed. Recipient availability and safety still require real partner input and staff review.

## A. Measured food leftover mass from tray images

FLIC was collected in an operational university canteen in Italy. Its public release contains {flic['source_rows']} paired tray records across {flic['tray_days']} collection days. The CSV provides measured grams and pixel counts before and after consumption for first course, second course, side dish, and bread. This analysis uses pixel counts as image-derived predictors of remaining grams; it does not run a food-recognition model on raw images.

The split is chronological by collection day: train {flic['train_days']} days ({flic['train_start']}–{flic['train_end']}), validation {flic['validation_days']} days ({flic['validation_start']}–{flic['validation_end']}), and final test {flic['test_days']} days ({flic['test_start']}–{flic['test_end']}). Records from a date stay together. Validation MAE selected **{flic['selected']}**. The model is then refit on train plus validation before final test scoring.

### Test performance for remaining-mass estimation

| Method | Selected on validation | Test MAE (g/item) | Test RMSE (g/item) | Test WAPE |
|---|:---:|---:|---:|---:|
{f_rows}

The selected method achieved test MAE **{selected['Test MAE (g per course item)']:.2f} g per course item**, RMSE **{selected['Test RMSE (g per course item)']:.2f} g**, and WAPE **{selected['Test WAPE (%)']:.1f}%**. WAPE divides total absolute mass error by total measured leftover mass, so it is aggregate-relative rather than a per-item percentage. These metrics concern after-meal plate leftovers and should not be presented as donation eligibility or kitchen surplus.

### Observed leftovers by course category

| Course category | Measured leftover mass (g) | Served mass (g) | Leftover / served | Mean leftover (g/tray-course) |
|---|---:|---:|---:|---:|
{c_rows}

Course-level mass identifies where this sample recorded more plate leftover. It cannot on its own establish why diners left food or whether an unserved batch is safe to donate.

## B. Pickup-to-delivery scheduling test

FoodGo (Carnegie Mellon / Mobility21, Zenodo 3801643) contains {foodgo['order_count']} donation-order examples and {foodgo['volunteer_count']} volunteer records. The orders include quantity, perishability, coordinates, and pickup/drop-off time windows; volunteer records include vehicle capacity, start/end coordinates, and availability windows. This copy has {foodgo['perishable_order_count']} perishable requests, {foodgo['total_units']} requested units, and {foodgo['total_vehicle_capacity']} total units of driver capacity.

For a compact, reproducible comparison, each volunteer is assigned at most one pickup-delivery run. Candidate assignments must meet the order's quantity/capacity and pickup/drop-off windows. The route-distance proxy is a straight-line (haversine) estimate for volunteer start → donor → recipient → volunteer end, with an assumed average speed of 25 km/h to check shift completion. This does not use road routes, traffic, multiple stops per volunteer, or real-time driver tracking. The assignment optimizer compares a distance-first objective with an objective that prioritizes perishable requests before route distance.

| Assignment policy | Matched pickups | Food units matched | Perishable pickups | Perishable units matched | Total trip-distance proxy (km) | Mean proxy per trip (km) |
|---|---:|---:|---:|---:|---:|---:|
{g_rows}

This demonstrates how quantity, perishability, driver capacity, availability, and pickup windows can affect assignments. Since it is a single-run benchmark using a US test dataset and simplified distances, it is an algorithm demonstration, not a prediction of local donation performance.

## Food suitability and live-data boundary

The image benchmark estimates food remaining on plates; it does not judge edibility. In an operational system, categories should distinguish at least **unserved kitchen surplus**, **sealed packaged surplus**, **served/exposed food**, and **inedible scraps**. Only responsible food-safety staff can approve an item for donation using its preparation/collection time, temperature and handling log, packaging, and approved local procedure. FSSAI's surplus-food rules require safe food, suitable handling/storage/transport, timely distribution within shelf life, and labeling. The application should therefore show “candidate for staff assessment” rather than “safe to donate.”

For a local pilot, actual supply quantities and times must come from the kitchen; current demand, recipient capacity, storage, and pickup windows must come from verified organizations; and driver schedules/vehicle capacity must come from volunteers or a transport partner. The public FSSAI agency directory can seed outreach, but it is not a live demand feed. Road distance can later be replaced with a routing service once verified addresses are available.

## Reproducibility and sources

Run `python -m src.public_resource_benchmarks` to regenerate the results, assignment CSVs, and this report from the included source CSVs. The included FLIC source tables are from Piccoli et al. (2026), *Applied Sciences*, 16(11), 5465, CC BY 4.0: https://doi.org/10.3390/app16115465. FoodGo test data: Rubinstein (2020), Mobility21, Carnegie Mellon University, CC BY 4.0: https://doi.org/10.5281/zenodo.3801643. Indian food donation handling: FSSAI, Food Safety and Standards (Recovery and Distribution of Surplus Food) Regulations, 2019: https://fssai.gov.in/upload/uploadfiles/files/Gazette_Notification_Surplus_Food_06_08_2019.pdf. The FSSAI agency directory is at https://sharefood.eatrightindia.gov.in/agency-list.html.
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")
    return flic, foodgo


if __name__ == "__main__":
    flic_result, foodgo_result = save_resource_benchmarks()
    print(f"FLIC: {flic_result['source_rows']} trays, {flic_result['selected']}, test MAE {flic_result['results'].loc[flic_result['results']['Selected by validation'], 'Test MAE (g per course item)'].iloc[0]:.2f} g/item")
    print(foodgo_result["results"].to_string(index=False))
    print(f"Saved {REPORT}")
