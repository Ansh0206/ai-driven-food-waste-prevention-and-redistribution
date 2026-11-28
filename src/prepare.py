"""Cost-sensitive preparation recommendation."""
from scipy.stats import norm
import numpy as np


def recommend_quantity(forecast: float, validation_errors, shortage_cost: float, waste_cost: float):
    cu, co = max(float(shortage_cost), 0.01), max(float(waste_cost), 0.01)
    cr = cu / (cu + co)
    sigma = float(np.std(validation_errors, ddof=1)) if len(validation_errors) > 1 else 0.0
    z = float(norm.ppf(cr))
    quantity = max(0, int(np.ceil(forecast + z * sigma)))
    return {"quantity": quantity, "critical_ratio": cr, "z": z, "sigma": sigma}


def outcomes(demand, prepared):
    demand, prepared = np.asarray(demand), np.asarray(prepared)
    return {"waste": np.maximum(prepared - demand, 0), "shortage": np.maximum(demand - prepared, 0)}
