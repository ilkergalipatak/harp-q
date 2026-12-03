"""Validate mincore readings alongside (never instead of) actual cache decisions."""

if __package__:
    from .host_reserve import bounds
else:  # standalone, hash-pinned evidence directory on the GPU host
    from host_reserve import bounds


def summarize(rows, trace, limit):
    slot_sizes = [2621440, 1114112] * 2
    common_size, parent_guard = 48168960, sum(slot_sizes)
    if not rows or len(rows) != len(trace):
        raise ValueError("incomplete physical witness")
    common_samples, parent_samples, charges = [], [], []
    different = kept = 0
    for row, observed in zip(rows, trace, strict=True):
        name, size, charge, common, parents, actual, shadow = row
        if (type(actual) is not bool or type(shadow) is not bool
                or observed != [name, size, charge, actual]
                or type(common) is not int or common % 4096
                or len(parents) != 4
                or any(type(n) is not int or n % 4096 or not 0 <= n <= cap
                       for n, cap in zip(parents, slot_sizes, strict=True))
                or (actual, shadow) != bounds(charge, size, limit, common_size, common, parent_guard)):
            raise ValueError("invalid physical witness")
        common_samples.append(common)
        parent_samples.append(sum(parents))
        charges.append(charge)
        different += actual != shadow
        kept += actual
    def span(values):
        return [min(values), max(values)]
    return dict(samples=len(rows), kept=kept, different=different, common=span(common_samples),
                parents=span(parent_samples), charges=span(charges))
