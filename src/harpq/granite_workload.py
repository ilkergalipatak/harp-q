"""Prospective corpus sampling without inspecting the model or its routing."""
import numpy as np


def choose(ids,excluded,specials,count=16):
    if count<=0 or len(ids)<4*count:raise ValueError("insufficient strata")
    used={tuple(r[i:i+4]) for r in excluded for i in range(len(r)-3)}
    rng=np.random.default_rng(620419);starts=[];rows=[]
    for j in range(count):
        lo,hi=len(ids)*j//count,len(ids)*(j+1)//count
        for offset in rng.permutation(hi-lo-3):
            s=lo+int(offset);row=tuple(ids[s:s+4])
            if row not in used and not specials.intersection(row):
                starts.append(s);rows.append(list(row));used.add(row);break
        else:raise ValueError("empty eligible stratum")
    return starts,rows
