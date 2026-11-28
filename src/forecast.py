"""Chronological demand model comparison for the synthetic demo."""
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

FEATURES = ["dow", "meal_period", "is_weekend", "is_holiday", "is_exam_day",
            "temperature", "rainfall", "previous_day_demand", "rolling_7d_demand"]
CAT = ["meal_period"]
NUM = [c for c in FEATURES if c not in CAT]


def _smape(y, p):
    den = np.abs(y) + np.abs(p)
    return float(np.mean(np.where(den == 0, 0, 200 * np.abs(y - p) / den)))


def compare_models(df: pd.DataFrame):
    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data["dow"] = data["date"].dt.dayofweek
    dates = np.sort(data["date"].unique())
    train_end, valid_end = int(len(dates) * .70), int(len(dates) * .85)
    train_dates, valid_dates, test_dates = dates[:train_end], dates[train_end:valid_end], dates[valid_end:]
    train = data[data.date.isin(train_dates)]
    valid = data[data.date.isin(valid_dates)]
    test = data[data.date.isin(test_dates)]
    # Validation residuals are reserved for the preparation uncertainty estimate.
    Xfit, yfit = train[FEATURES], train.demand
    Xtest, ytest = test[FEATURES], test.demand.to_numpy()
    Xvalid, yvalid = valid[FEATURES], valid.demand.to_numpy()
    def preprocessor():
        return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT)], remainder="passthrough")
    models = {
        "Linear regression": make_pipeline(preprocessor(), LinearRegression()),
        "Random forest": make_pipeline(preprocessor(), RandomForestRegressor(n_estimators=160, min_samples_leaf=3, random_state=42, n_jobs=-1)),
    }
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = make_pipeline(preprocessor(), XGBRegressor(n_estimators=180, max_depth=4, learning_rate=.05,
                                                              subsample=.9, colsample_bytree=.9, objective="reg:squarederror",
                                                              random_state=42, n_jobs=4, verbosity=0))
    except ImportError:
        pass
    history = train.demand.mean()
    # Simple baselines use only the training period's prior-day / trailing demand features.
    preds = {"Historical average": np.full(len(test), history),
             "Moving average (7 day)": test.rolling_7d_demand.to_numpy()}
    validation_errors = {"Historical average": yvalid - history,
                         "Moving average (7 day)": yvalid - valid.rolling_7d_demand.to_numpy()}
    times = {name: 0.0 for name in preds}
    for name, model in models.items():
        start = perf_counter()
        model.fit(Xfit, yfit)
        validation_errors[name] = yvalid - np.maximum(0, model.predict(Xvalid))
        # Refit on train + validation only after collecting the validation residuals.
        fit = pd.concat([train, valid])
        model.fit(fit[FEATURES], fit.demand)
        times[name] = perf_counter() - start
        preds[name] = np.maximum(0, model.predict(Xtest))
    rows, residuals = [], {}
    for name, p in preds.items():
        rows.append({"Model": name, "MAE": mean_absolute_error(ytest, p),
                     "RMSE": mean_squared_error(ytest, p) ** .5, "sMAPE (%)": _smape(ytest, p),
                     "Fit time (s)": times[name]})
        residuals[name] = ytest - p
    return pd.DataFrame(rows).sort_values("MAE"), {"test": test.copy(), "actual": ytest,
            "predictions": preds, "residuals": residuals, "validation_errors": validation_errors,
            "fitted_models": models,
            "historical_mean": float(history),
            "split_dates": (str(train_dates[-1])[:10], str(valid_dates[-1])[:10], str(test_dates[0])[:10])}


def predict_scenario(details, model_name: str, service_date, meal_period: str,
                     is_holiday: bool, is_exam_day: bool, temperature: float,
                     rainfall: float, recent_demand):
    """Predict one future service from user-entered conditions and past demand only."""
    date = pd.Timestamp(service_date)
    history = np.asarray(recent_demand, dtype=float)
    features = pd.DataFrame([{
        "dow": date.dayofweek, "meal_period": meal_period,
        "is_weekend": int(date.dayofweek >= 5), "is_holiday": int(is_holiday),
        "is_exam_day": int(is_exam_day), "temperature": float(temperature),
        "rainfall": float(rainfall),
        "previous_day_demand": float(history[-1]) if len(history) else 0.0,
        "rolling_7d_demand": float(np.mean(history[-7:])) if len(history) else 0.0,
    }])
    if model_name in details["fitted_models"]:
        model = details["fitted_models"][model_name]
        return max(0.0, float(model.predict(features)[0]))
    if model_name == "Historical average":
        return max(0.0, float(details["historical_mean"]))
    return max(0.0, float(features.loc[0, "rolling_7d_demand"]))
