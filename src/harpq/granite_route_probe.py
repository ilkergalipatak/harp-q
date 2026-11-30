"""Paired estimates for a development-only Granite routing intervention."""
import numpy as np
from .granite_progressive import quality_delta

PINS={"bf16":"9b2444626f27f86ab1a317103ebf1d353ab53cfb0d8594487ed7ab5ca0c9f376",
      "native":"cc8bf247cdeee71127e3e45b88661d8b2b9e01b694863eacc1cf7a7b487e1898"}


def same_control(a,b):
    if len(a)!=3 or len(b)!=3 or not all(np.array_equal(x,y) for x,y in zip(a,b,strict=True)):
        raise ValueError("live control loss, predictions or ordered router identities changed")


def validate_counts(calls,sets):
    n=64*64*24
    if (set(calls)!={"bf16","native","sets","gates","both"} or set(calls)!=set(sets)
            or any(c!=n for c in calls.values()) or any(not 0<=m<=n for m in sets.values())
            or any(sets[k]!=n for k in ("bf16","sets","both"))):
        raise ValueError("incomplete full-model forced routing")


def summarize(losses):
    if set(losses)!={"bf16","native","sets","gates","both"}:
        raise ValueError("missing factorial control")
    cells={arm:dict(ppl=float(np.exp(x.mean())),vs_native=quality_delta(x,losses["native"],64),
                    vs_bf16=quality_delta(x,losses["bf16"],64)) for arm,x in losses.items()}
    n,s,g,b,f=[losses[k].mean() for k in ("native","sets","gates","both","bf16")]
    return dict(cells=cells,interaction_nll=float(b-s-g+n),residual_nll=float(b-f),
                external_oracle_recovery_fraction=float((n-b)/(n-f)) if n!=f else None)
