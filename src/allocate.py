"""Fair-share surplus allocation and nearest-recipient greedy baseline."""
from math import ceil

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
    if not needs:
        return [], "Max-min coverage allocation (no recipients configured)"

    effective_needs = [min(max(0, int(needs[j])), max(0, int(capacities[j]))) for j in range(len(needs))]
    available = min(surplus, sum(effective_needs))
    if available == 0:
        return [0] * len(needs), "Max-min coverage allocation (no allocable surplus)"

    # Find the highest common coverage fraction whose integer minimum
    # allocations fit within the available surplus.
    low, high = 0.0, 1.0
    for _ in range(64):
        middle = (low + high) / 2
        minimums = [int(ceil(middle * need - 1e-10)) if need else 0 for need in effective_needs]
        if sum(minimums) <= available:
            low = middle
        else:
            high = middle

    allocations = [int(ceil(low * need - 1e-10)) if need else 0 for need in effective_needs]
    remaining = available - sum(allocations)
    # Once the best common coverage is secured, use any remaining meals
    # on the shortest-distance recipients first.
    for j in sorted(range(len(needs)), key=lambda index: distances[index]):
        extra = min(remaining, effective_needs[j] - allocations[j])
        allocations[j] += extra
        remaining -= extra
        if remaining <= 0:
            break
    return allocations, "Max-min recipient coverage, then nearest-distance allocation"


def allocation_summary(alloc, needs=None, distances=None, capacities=None):
    needs = list(NEEDS if needs is None else needs)
    distances = list(DISTANCES_KM if distances is None else distances)
    capacities = list(CAPACITIES if capacities is None else capacities)
    effective_needs = [min(max(0, int(needs[j])), max(0, int(capacities[j]))) for j in range(len(needs))]
    coverage = [alloc[j] / effective_needs[j] for j in range(len(needs)) if effective_needs[j] > 0]
    return {"recovered": sum(alloc), "unmet": sum(max(0, needs[j] - alloc[j]) for j in range(len(needs))),
            "distance_weighted_units": sum(alloc[j] * distances[j] for j in range(len(needs))),
            "minimum_coverage": min(coverage) if coverage else 0.0}
