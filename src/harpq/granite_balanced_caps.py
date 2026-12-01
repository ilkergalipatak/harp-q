"""Prospective paired test of two admitted memory/reader configurations."""
import numpy as np


def jobs():
    for wave, order in ((0,"WT"), (1,"TW"), (1,"WT"), (0,"TW")):
        for arm in order:
            yield (wave, "tight", "ahead") if arm == "T" else (wave, "wide", "serial")


def assess(times, host, device):
    times = np.asarray(times, dtype=float)
    peaks = np.asarray([host, device])
    if (times.shape != (8,8,16) or peaks.shape != (2,8) or
            any(not np.isfinite(a).all() or a.min() <= 0 for a in (times,peaks))):
        raise ValueError("expected eight complete scopes, positive durations and peaks")
    roster = list(jobs())
    tight = np.array([b=="tight" for _,b,_ in roster])
    pairs = []
    for i in range(0,8,2):
        t,w = (times[i],times[i+1]) if tight[i] else (times[i+1],times[i])
        pairs.append(dict(wave=roster[i][0], first=roster[i][1],
                          mean_ms=[a.mean()/1e6 for a in (t,w)],
                          p95_ms=[np.quantile(a,.95)/1e6 for a in (t,w)],
                          mean_ratio=t.mean()/w.mean(),p95_ratio=np.quantile(t,.95)/np.quantile(w,.95)))
    wins=[]
    for wave in (0,1):
        mask=np.array([k==wave for k,_,_ in roster])
        wins.append(int((times[mask&tight].mean(axis=(0,2)) < times[mask&~tight].mean(axis=(0,2))).sum()))
    lower=bool((peaks[:,tight].max(axis=1)<peaks[:,~tight].min(axis=1)).all())
    return dict(pairs=pairs,prompt_wins=wins,lower_peaks=lower,
                passes=bool(lower and wins==[8,8] and all(max(p["mean_ratio"],p["p95_ratio"])<=.95 for p in pairs)))
