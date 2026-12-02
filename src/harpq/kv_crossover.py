"""Paired diagnostic contrasts; none of these are deployment quality gates."""
import re
import numpy as np


SOURCES = {"LL":("L","L",False), "LH":("L","L",True), "HL":("H","H",False),
           "HH":("H","H",True), "KH":("H","L",True), "VH":("L","H",True)}


def verified_batch(row, sealed):
    pos = row["row"]
    if pos != sealed["row"] or pos not in range(0,64,8) or len(sealed["steps"])!=9:
        raise ValueError("invalid history batch")
    def hashes(v):
        return len(v)==2 and all(isinstance(h,str) and re.fullmatch("[0-9a-f]{64}",h) for h in v)
    def check(s, j, old, high, oracle):
        st,mb,n,guest,prior,held,loss,h,k,err = s
        want = (1806,672) if high and not old else (1596,448)
        if (st!=j or (mb,n)!=want or (pos and guest!=mb<<20) or guest<0
                or (prior,held)!=(old*(210<<20),high*(210<<20)) or not hashes([h,k])
                or np.shape(loss)!=(8,) or not np.isfinite(loss).all() or min(loss)<0
                or (err is None)!= (not oracle) or (oracle and not 0<=err<.004)):
            raise ValueError("unverified score, reference agreement or first-use charge")
    parents = row["parents"]
    if set(parents)!={"L","H"} or not all(hashes(v) for v in parents.values()) or any(
            a==b for a,b in zip(parents["L"],parents["H"])):
        raise ValueError("invalid parent identities")
    for s in "LH":
        if len(row["prefix"][s])!=3:
            raise ValueError("incomplete KV prefix")
        for j,rec in enumerate(row["prefix"][s]):
            check(rec,j,s=="H" and j>0,s=="H",True)
    if set(row["cells"])!=set(SOURCES) or set(row["incoming"])!=set(SOURCES):
        raise ValueError("missing crossover branch")
    result = {}
    for tag,(ks,vs,high) in SOURCES.items():
        if row["incoming"][tag]!=[parents[ks][0],parents[vs][1]]:
            raise ValueError("wrong incoming keys or values")
        steps = row["cells"][tag]
        if len(steps)!=(6 if tag in ("LH","HH") else 1):
            raise ValueError("wrong continuation length")
        for j,rec in enumerate(steps,3):
            check(rec,j,3<j<=7,high and j<=6,(tag=="LL" or tag=="HH" and j<=6))
        values = np.asarray([s[6] for s in steps]).T
        result[tag] = values if len(steps)>1 else values[:,0]
    for s,t in zip(row["prefix"]["L"]+row["cells"]["LH"],sealed["steps"],strict=True):
        if [s[0],s[6],s[7],s[8],s[1],s[2]]!=t[:6]:
            raise ValueError("mixed path did not reproduce sealed scores/KV/reads")
    return result


def contrasts(cells, q4):
    data = {k:np.asarray(v,dtype=np.float64) for k,v in cells.items()}
    if set(data)!={"LL","LH","HL","HH","KH","VH"}:
        raise ValueError("incomplete precision crossover")
    q = np.asarray(q4,dtype=np.float64)
    for k,v in {**data,"q4":q}.items():
        if (v.shape!=((64,6) if k in ("LH","HH","q4") else (64,))
                or not np.isfinite(v).all() or (v<0).any()):
            raise ValueError("expected finite losses on the registered histories")
    u,h = data["LH"],data["HH"]
    l,r = u[:,0],h[:,0]
    diffs = {"history_at_high":l-r, "current_at_low_history":data["LL"]-l,
             "current_at_high_history":data["HL"]-r, "history_at_low":data["LL"]-data["HL"],
             "history_current_interaction":(data["LL"]-l)-(data["HL"]-r),
             "K_replacement":l-data["KH"], "V_replacement":l-data["VH"],
             "KV_nonadditivity":(l-r)-(l-data["KH"])-(l-data["VH"]),
             "high_history_vs_q4":r-q[:,0], "low_history_vs_q4":l-q[:,0],
             "four_high_history":(u-h)[:,:4].mean(1),
             "four_high_residual":(h-q)[:,:4].mean(1),
             "four_high_total":(u-q)[:,:4].mean(1),
             "two_after_release":(u-h)[:,4:].mean(1)}
    ix = np.random.default_rng(620742).integers(64,size=(10000,64))
    return {name:dict(mean=float(d.mean()),ci=np.quantile(d[ix].mean(1),[.025,.975]).tolist(),
                      halves=[float(t.mean()) for t in np.split(d,2)],positive=int((d>0).sum()))
            for name,d in diffs.items()}
