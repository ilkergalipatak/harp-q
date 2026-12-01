"""Optimistic savings bound for a fixed RAM pool; no timing model."""
from fractions import Fraction


def fractional_savings(rows, budget):
    """Maximum value with fractional items, each (capacity cost, file bytes saved)."""
    if type(budget) is not int or budget < 0:
        raise ValueError('negative or non-integer capacity')
    items = []
    for size, saved in rows:
        if type(size) is not int or type(saved) is not int or size <= 0 or saved < 0:
            raise ValueError('invalid indivisible item')
        items.append((Fraction(saved,size), size))
    total = Fraction()
    for ratio, size in sorted(items,reverse=True):
        take = min(budget,size)
        total += take*ratio
        budget -= take
        if not budget:
            break
    return total
