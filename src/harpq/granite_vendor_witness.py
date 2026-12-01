"""Frozen schedule and strict bitwise comparison for the isolated attention worker."""
import re
import numpy as np


LATE_SEEDS = (620452, 620453)


def repair_gate(old_digests, panels):
    """Both budgets must reproduce both independent references, including signed zero."""
    if len(panels) != 2:
        raise ValueError("expected original and fresh panels")
    seen = set()
    for i, (seed, panel) in enumerate(zip(LATE_SEEDS, panels)):
        if not isinstance(panel, dict) or not {"seed", "operands", "reference", "outputs"} <= panel.keys():
            raise ValueError("incomplete panel")
        pins = (panel["operands"], panel["reference"])
        if (panel["seed"] != seed or
                not all(isinstance(h, str) and re.fullmatch(r"[a-f0-9]{64}", h) for h in pins) or
                len(set(pins)) != 2 or seen.intersection(pins) or
                (i == 0 and pins != tuple(old_digests)) or
                panel["outputs"] not in ((pins[1], pins[1]), [pins[1], pins[1]])):
            raise ValueError("invalid identity, repeated panel, or inexact output")
        seen.update(pins)
    return True


def cases(*, late64=False):
    if late64:
        yield from ((n,r) for n in range(32,65) for r in range(8))
        return
    for n in range(1, 33):
        for rep in range(8):
            yield n, rep
    for n in (13, 23, 24, 25):
        for rep in range(8, 14):
            yield n, rep


def compare(expected, actual, panel):
    differences = []
    for n, rep in panel:
        row = {'length': n, 'rep': rep}
        for op, count in (('qk', 16*n), ('av', 16*64)):
            size = 2 * count
            a, b = expected.read(size), actual.read(size)
            if len(a) != size or len(b) != size:
                raise ValueError('short BF16 row')
            row[op] = int(np.count_nonzero(np.frombuffer(a, '<u2') != np.frombuffer(b, '<u2')))
        differences.append(row)
    if expected.read(1) or actual.read(1):
        raise ValueError('trailing BF16 rows')
    return differences


def summarize_late(rows):
    panel=list(cases(late64=True))
    if ([(r["length"],r["rep"]) for r in rows]!=panel or
            any(not (0<=r["qk"]<=16*r["length"] and 0<=r["av"]<=1024) for r in rows)):
        raise ValueError("incomplete or impossible long attention comparison")
    by={str(n):{k:sum(r[k] for r in rows if r["length"]==n) for k in ("qk","av")} for n in range(32,65)}
    return dict(cases=len(rows),outputs=sum(16*(n+64) for n,_ in panel),discrepancies=by,
                sentinel_exact=not any(by["32"].values()),products_pass=not any(any(v.values()) for v in by.values()))


def operands(stream, panel):
    """Read packed BF16 words without changing their order or signed zeros."""
    for n,rep in panel:
        if stream.read(1)!=bytes([n]):raise ValueError("wrong operand width")
        arrays=[]
        for shape in ((1,16,1,64),(1,16,n,64),(1,16,1,n),(1,16,n,64)):
            size=int(np.prod(shape))*2
            raw=stream.read(size)
            if len(raw)!=size:raise ValueError("short operand")
            arrays.append(np.frombuffer(raw,"<u2").reshape(shape))
        yield n,rep,*arrays
    if stream.read(1):raise ValueError("trailing operand")
