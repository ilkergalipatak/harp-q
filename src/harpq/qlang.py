"""Fixed all-layer Mistral language-quality protocol, not a device throughput test."""
from math import log
import numpy as np
from .anchor_packets import paired_gate

SEAL="bc6b7c315226d0acee96e0847a5111957345012e2cc14452d9cbc59f8edf6085"
PINS=dict(fit="b642d6a113f5e8986dc36b113b09a561a22302676231e0db968f3fb6489b3f20",
          wiki="c640f1727cc294660d2c34645dfe170a61550bc5b4d20ccbeb7bd08e68616e45",
          play="339ea0d2b6c5ef7f90cc48e9f073ee9e21163b3cdcd6dcd1fc8611706fc81a80",
          replay="8b24d039a9a6a473d0a0fc17f9111ea337e32d21525ba2d1d49357f38667fa95")
ARMS=("base","static","dynamic","full")


def layout(perm,static,rows,k):
    if (rows<=0 or rows%4 or not 0<k<=rows//4 or perm.shape!=(rows,) or perm.dtype!=np.uint16
            or not np.array_equal(np.sort(perm),np.arange(rows)) or static.shape!=(k,)
            or static.dtype!=np.uint16 or len(np.unique(static))!=k or static.max()>=rows//4):
        raise ValueError("invalid original-to-leaf layout")
    return np.argsort(perm)


def static_plan(energy,perm,k):
    e=np.asarray(energy)
    if e.shape!=perm.shape or not np.isfinite(e).all() or (e<0).any():raise ValueError("invalid calibration energy")
    s=np.argsort(-e[perm].reshape(-1,4).sum(1),kind="stable")[:k].astype("<u2")
    layout(perm,s,len(e),k)
    return s


def depth(name,arm):
    if arm=="w8":return 4
    if arm not in (*ARMS,"fit"):raise ValueError("unknown study arm")
    if ".self_attn." in name:return 4
    if name.endswith(".gate_proj"):return 2
    if name.endswith(".down_proj"):return 3
    if name.endswith(".up_proj"):return 2 if arm=="base" else 3
    raise ValueError("unexpected projection")


def compare(windows):
    if set(windows)!={*ARMS,"external"}:raise ValueError("missing language control")
    losses={k:float(np.mean(v)) for k,v in windows.items()}
    pairs={k:paired_gate(windows["dynamic"],windows[k]) for k in ("external","static","base","full")}
    return dict(nll=losses,ppl={k:float(np.exp(v)) for k,v in losses.items()},paired=pairs,
                passed=bool(pairs["external"]["upper95"]<=log(1.01) and pairs["static"]["upper95"]<0))


def diagnostic_depth(name,arm):
    if arm not in ("control","gate","down","both"):raise ValueError("unknown diagnostic")
    d=depth(name,"full")
    return d+int((name.endswith(".gate_proj") and arm in ("gate","both")) or
                 (name.endswith(".down_proj") and arm in ("down","both")))


def factor_effects(windows,external):
    if set(windows)!={"control","gate","down","both"}:raise ValueError("incomplete factorial")
    v={k:np.asarray(w,dtype="f8") for k,w in windows.items()}
    return dict(nll={k:float(w.mean()) for k,w in v.items()},
                against_control={k:paired_gate(v[k],v["control"]) for k in ("gate","down","both")},
                against_external={k:paired_gate(w,external) for k,w in v.items()},
                interaction=paired_gate(v["both"]-v["gate"],v["down"]-v["control"]))
