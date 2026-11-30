"""Select the next incremental input; never compare free runs after their histories differ."""
import math

PANEL = "24a8798800c5c579a8d117ca61dd3b2bd5025a2b5a6add77cacaf3934d8a3f51"
SEAL = "56bce7647ff53da9dd35aa0ff3d608d497f8e8bddb8e37f91d1a20199f3274f4"
WIRE = "45884e6b44ef6dba38db58c29b6537843d71af8fe9733bc5600c2182d2da98fc"
KERNEL = "6294e9bbaae622c31e648987d9a19cc131fea5ea603d05989adeb65abc979cd9"


def next_input(history, prediction, reference):
    if history not in ("common", "own") or not all(type(x) is int and 0 <= x < 32000
                                                   for x in (prediction, reference)):
        raise ValueError("invalid incremental request")
    chosen = prediction if history == "own" else reference
    if chosen == 2:
        return None, "eos" if history == "own" else "reference_eos"
    return chosen, None


def matched_history(left, right):
    """Lengths of the shared output prefix and comparable input prefix, including mismatch step."""
    n = min(len(left), len(right))
    match = next((i for i in range(n) if left[i] != right[i]), n)
    return match, min(n, match + 1)


def check_history(row, mode, fed, predicted, stop, horizon=8):
    """Offline replay of actual consumed IDs, independent of the worker's next-input selector."""
    n = len(predicted)
    if (mode not in ("own","common") or not 1 <= n <= horizon or len(row) < 16+horizon or
            len(fed) != n or any(type(v) is not int or not 0 <= v < 32000 for v in predicted)):
        raise ValueError("invalid request receipt")
    continuation = predicted if mode == "own" else row[16:16+horizon]
    expected = [row[15], *continuation[:n-1]]
    reason = "horizon"
    if 2 in continuation[:n-1]:
        raise ValueError("generation continued after EOS")
    if continuation[n-1] == 2 and (mode == "own" or n < horizon):
        reason = "eos" if mode == "own" else "reference_eos"
    if (fed != expected or stop != reason or (reason == "horizon" and n != horizon)):
        raise ValueError("changed history or unexplained early stop")


def common_totals(rows):
    if not rows or any(not (0 <= r["matched"] <= r["shared"] and r["shared"] > 0)
                       or not r["nll"] or len(r["nll"]) != 2
                       or not all(math.isfinite(y) for y in r["nll"]) for r in rows):
        raise ValueError("common-history empirical NLLs required")
    targets = sum(r["shared"] for r in rows)
    nll = [sum(r["shared"]*r["nll"][i] for r in rows)/targets for i in range(2)]
    delta = nll[0]-nll[1]
    return dict(requests=len(rows), targets=targets, same=sum(r["matched"] for r in rows),
                packet_nll=nll[0], control_nll=nll[1], delta_nll=delta, relative_ppl=math.expm1(delta))


def select_bulk_rows(x):
    import numpy as np
    if x.shape != (4,23,32000) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("invalid causal full-history oracle")
    return x[:,15:23,:]
