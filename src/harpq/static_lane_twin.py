"""Exact-weight static comparator for the fixed even-terminal policy (not timing)."""
import re


def static_twin(native, middle, claimed):
    for bank in (native, middle, claimed):
        if len(bank) != 32 or any(len(row) != 2 or any(
                not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h)
                for h in row) for row in bank):
            raise ValueError("expected 32 pairs of gate/up SHA-256 values")
    if any(claimed[i] != (middle if i%2 else native)[i] for i in range(32)):
        raise ValueError("static twin differs from resident full-model weights")
    return 64


def fixed_groups():
    """A constructive, exact 210 MiB placement; widths and quotas never use token histories."""
    seen = [0, 0]
    for layer in range(32):
        kind = layer%2
        for group in range(14):
            n = 8*(589824 if not kind else 327680+139264)
            yield layer, group, n, seen[kind] < (34, 16)[kind]
            seen[kind] += 1
