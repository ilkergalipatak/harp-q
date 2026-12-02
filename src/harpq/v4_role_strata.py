"""Privileged interventions used only to locate recoverable Mistral quality loss."""
import numpy as np

SINGLES=('up-paid','up-unpaid','down-paid','down-unpaid')
ARMS=('base',*SINGLES,'up-all','down-all','both')


def endpoints(arm,role,original_bank,bf):
    if arm not in ARMS or role not in ('up','down') or len(original_bank)!=(2 if role=='up' else 4):
        raise ValueError('invalid role intervention')
    if arm!='both' and not arm.startswith(role+'-'):return original_bank
    if arm=='both' or arm.endswith('-all'):return [bf]*len(original_bank)
    if arm.endswith('-unpaid'):return [bf,*original_bank[1:]]
    return [original_bank[0],*[bf]*(len(original_bank)-1)]


def nominate(base,singles):
    base=np.asarray(base)
    if base.shape!=(64,) or set(singles)!=set(SINGLES) or not np.isfinite(base).all():raise ValueError('incomplete comparison')
    draws=np.random.default_rng(620520).integers(0,64,(10000,64));results={};passed=[]
    for arm in SINGLES:
        v=np.asarray(singles[arm]);d=v-base
        if v.shape!=base.shape or not np.isfinite(d).all():raise ValueError('invalid per-window loss')
        upper=float(np.quantile(d[draws].mean(1),1-.05/4));avg=float(d.mean())
        qualifies=bool(upper<0 and max(d[:32].mean(),d[32:].mean())<0 and np.expm1(avg)<=-.01)
        results[arm]=dict(adjusted_upper_nll=upper,qualifies=qualifies)
        if qualifies:passed.append((avg,arm))
    return dict(choice=min(passed)[1] if passed else None,individual=results)
