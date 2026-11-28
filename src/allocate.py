"""Simulated surplus allocation and nearest-recipient greedy baseline."""
import numpy as np

RECIPIENTS = ["Community kitchen", "Student support centre", "Local shelter", "Neighbourhood pantry"]
CAPACITIES = [95, 70, 85, 60]
DISTANCES_KM = [2.4, 1.2, 4.1, 3.0]
NEEDS = [90, 75, 80, 65]


def greedy_allocate(surplus, needs=None, capacities=None, distances=None):
    needs = list(NEEDS if needs is None else needs)
    capacities = list(CAPACITIES if capacities is None else capacities)
    distances = list(DISTANCES_KM if distances is None else distances)
    remaining = max(0, int(surplus)); alloc = [0] * len(needs)
    for j in sorted(range(len(needs)), key=lambda x: distances[x]):
        qty = min(remaining, needs[j], capacities[j]); alloc[j] = qty; remaining -= qty
    return alloc


def optimize_allocate(surplus, needs=None, capacities=None, distances=None):
    needs = list(NEEDS if needs is None else needs)
    capacities = list(CAPACITIES if capacities is None else capacities)
    distances = list(DISTANCES_KM if distances is None else distances)
    surplus = max(0, int(surplus))
    try:
        import pulp
        prob = pulp.LpProblem("surplus_allocation", pulp.LpMinimize)
        if hasattr(prob, "add_variable"):
            variable = prob.add_variable
        else:
            variable = pulp.LpVariable
        x = [variable(f"x_{j}", lowBound=0, upBound=min(needs[j], capacities[j]), cat="Integer") for j in range(len(needs))]
        unmet = [variable(f"unmet_{j}", lowBound=0, cat="Integer") for j in range(len(needs))]
        unrecovered = variable("unrecovered", lowBound=0, cat="Integer")
        prob += pulp.lpSum(distances[j] * x[j] for j in range(len(needs))) + 100 * pulp.lpSum(unmet) + 100 * unrecovered
        prob += pulp.lpSum(x) + unrecovered == surplus
        for j in range(len(needs)): prob += x[j] + unmet[j] >= needs[j]
        if not needs:
            return [], "PuLP optimal solution (no recipients configured)"
        solve_result = prob.solve(pulp.COIN_CMD(msg=False))
        optimal = (solve_result.status_str == "Optimal" if hasattr(solve_result, "status_str")
                   else pulp.LpStatus[prob.status] == "Optimal")
        if optimal:
            return [int(round(v.value() or 0)) for v in x], "PuLP optimal solution"
    except (ImportError, Exception):
        pass
    return greedy_allocate(surplus, needs, capacities, distances), "Greedy fallback (PuLP unavailable or solver failed)"


def allocation_summary(alloc, needs=None, distances=None):
    needs = list(NEEDS if needs is None else needs)
    distances = list(DISTANCES_KM if distances is None else distances)
    return {"recovered": sum(alloc), "unmet": sum(max(0, needs[j] - alloc[j]) for j in range(len(needs))),
            "distance_weighted_units": sum(alloc[j] * distances[j] for j in range(len(needs)))}
