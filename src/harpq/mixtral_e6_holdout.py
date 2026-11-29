"""Outcome-blind sampling and paired, window-clustered route metrics."""
import numpy as np

PREFILL, DECODE, WINDOWS = 6, 32, 24
LENGTH = PREFILL + DECODE


def select_windows(corpus, old, count=WINDOWS, *, seed=620291):
    rng = np.random.Generator(np.random.PCG64(seed))
    used = list(old)
    def grams(s, n):
        return {tuple(corpus[j:j+12]) for j in range(s, s+n-11)}
    seen = set().union(*(grams(s, n) for s, n in used))
    starts = []
    for i in range(count):
        lo, hi = i*len(corpus)//count, (i+1)*len(corpus)//count
        for off in rng.permutation(hi-lo-LENGTH+1):
            s = lo + int(off)
            if any(s < t+n+64 and t < s+LENGTH+64 for t, n in used):
                continue
            text = grams(s, LENGTH)
            if text & seen:
                continue
            seen.update(text); used.append((s, LENGTH)); starts.append(s)
            break
        else:
            raise ValueError('no admissible text window in stratum')
    return starts, np.stack([corpus[s:s+LENGTH] for s in starts])


def transitions(gold, before, after, ordered=False):
    arr = [np.asarray(x).reshape(-1, 2) for x in (gold, before, after)]
    if not all(x.shape == arr[0].shape for x in arr):
        raise ValueError('unpaired routes')
    g, q, m = arr if ordered else [np.sort(x, axis=1) for x in arr]
    c0, c1 = (g == q).all(1), (g == m).all(1)
    return dict(n=len(g), wrong=int((~c0).sum()), fixed=int((~c0 & c1).sum()),
                broken=int((c0 & ~c1).sum()), correct_after=int(c1.sum()))


def summary(rows):
    if [(r['window'], r['pos']) for r in rows] != [
            (j, p) for j in range(WINDOWS) for p in range(PREFILL,LENGTH)]:
        raise ValueError('incomplete paired panel')
    for r in rows:
        if (6 not in r['q0'] and r['q1'] != r['patched']) or any(
            len(v)!=2 or len(set(v))!=2 or any(type(x)!=int or not 0<=x<8 for x in v)
            for v in (r['q0'],r['bf0'],r['q1'],r['bf1'],r['patched'])):
            raise ValueError('bad route or inactive intervention changed route')
    def calc(rs, ordered=False):
        return transitions(*[[r[k] for r in rs] for k in ('bf1','q1','patched')],ordered=ordered)
    active = [r for r in rows if 6 in r['q0']]
    groups = {'all':rows, 'q_active':active, 'both_active':[r for r in active if 6 in r['bf0']],
              'forced_teacher':[r for r in active if 6 not in r['bf0']],
              'inactive':[r for r in rows if 6 not in r['q0']]}
    counts = {key:{'set':calc(group), 'ordered':calc(group,True)} for key,group in groups.items()}
    per_window = [calc(rows[i:i+DECODE]) for i in range(0,len(rows),DECODE)]
    draws = np.random.default_rng(620292).integers(WINDOWS,size=(10000,WINDOWS))
    def resample(key):
        return np.array([v[key] for v in per_window])[draws].sum(axis=1)
    net = (resample('fixed')-resample('broken'))/len(rows)
    wrong = resample('wrong'); nonzero=wrong>0
    def ci(x):
        return np.quantile(x,[.025,.975]).tolist() if len(x) else None
    return dict(counts=counts, per_window=per_window, net_ci=ci(net),
                repair_ci=ci(resample('fixed')[nonzero]/wrong[nonzero]),
                zero_denominator_draws=int((~nonzero).sum()))
