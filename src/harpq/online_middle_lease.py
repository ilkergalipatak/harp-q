"""Causal cache transitions and exact byte bounds for a finite operating envelope."""
from fractions import Fraction
from itertools import product

GRANTS = (0, 105, 210)


def acquire(resident, desired):
    """Return what survives eviction and what still has to be acquired."""
    return resident & desired, desired - resident


def edge_walk(rng):
    # Hierholzer traversal: random choices are made by the supervisor only.
    edges = {v: list(GRANTS) for v in GRANTS}
    for destinations in edges.values():
        rng.shuffle(destinations)
    stack, result = [0], []
    while stack:
        current = stack[-1]
        if edges[current]:
            stack.append(edges[current].pop())
        else:
            result.append(stack.pop())
    return tuple(reversed(result))


def savings_range(prices, states, length, cold_extra):
    """Exact min/max over paths, not averages of percentages for single calls."""
    if length < 1 or cold_extra < 0 or 0 not in states:
        raise ValueError("invalid empty-cache experiment")
    low = high = None
    for path in product(states, repeat=length):
        a = b = cold_extra
        previous = 0
        for current in path:
            x, y = prices[previous, current]
            a += x
            b += y
            previous = current
        value = 1 - Fraction(a, b)
        low = value if low is None else min(low, value)
        high = value if high is None else max(high, value)
    return low, high
