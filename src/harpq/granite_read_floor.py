"""Translate previously observed physical cache hits into stage-file reads."""


def reads_for(sizes, record):
    depth, tier, file_bytes = record
    if (len(sizes) != 4 or any(type(n) is not int or n <= 0 or n % 4096 for n in sizes)
            or depth not in (3, 4) or tier not in ("disk", "gpu", "ram")):
        raise ValueError("invalid stage sizes or cache record")
    stages = list(range(0 if tier == "disk" else 3, depth))
    if sum(sizes[i] for i in stages) != file_bytes:
        raise ValueError("scheduled bytes differ from measured witness")
    return stages


def validate_token(record, routed_rows):
    """Audit against the original inference receipts, independently of the scheduler."""
    ns, opens, actual_bytes = record
    rows = list(routed_rows)
    expected = sum(r[1] if r[2] == "disk" else int(r[1] == 4) for r in rows)
    if (not all(type(v) is int for v in record) or ns <= 0 or
            any(r[1] not in (3, 4) or r[2] not in ("ram", "gpu", "disk") for r in rows) or
            opens != expected or actual_bytes != sum(r[3] for r in rows)):
        raise ValueError("replay differs from observed token")
    return ns
