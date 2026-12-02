"""Privileged interventions used only to locate recoverable Mistral quality loss."""
import numpy as np

SINGLES=('up-paid','up-unpaid','down-paid','down-unpaid')
ARMS=('base',*SINGLES,'up-all','down-all','both')
DEPTH=tuple(f'up-L{i:02d}' for i in (0,8,16,24))


def up_transfer(arm,layer):
    if arm not in ('base','late','early') or not 0<=layer<32:raise ValueError('invalid up purchase')
    change=0 if arm=='base' else 8 if (layer>=16)==(arm=='late') else -8
    return (20+change,60,12,0),True


def depth_role(arm,layer):
    if not 0<=layer<32 or arm not in ('base','up-unpaid',*DEPTH):raise ValueError('invalid unpaid range')
    return 'up-unpaid' if arm=='up-unpaid' or arm==DEPTH[layer//8] else 'base'


def concentration(base,whole,parts):
    b,f=map(np.asarray,(base,whole))
    if b.shape!=(64,) or f.shape!=b.shape or set(parts)!=set(DEPTH) or not np.isfinite([b,f]).all():
        raise ValueError('incomplete depth experiment')
    all_delta=f-b;full=float(all_delta.mean());rows={};passed=[]
    draws=np.random.default_rng(620527).integers(0,64,(10000,64))
    for k in DEPTH:
        arr=np.asarray(parts[k])
        if arr.shape!=b.shape or not np.isfinite(arr).all():raise ValueError('invalid quarter scores')
        d=arr-b;delta=float(d.mean());upper=float(np.quantile((d-.5*all_delta)[draws].mean(1),1-.05/4))
        ok=bool(full<0 and upper<0 and max(d[:32].mean(),d[32:].mean())<0)
        rows[k]=dict(gain_fraction=delta/full if full<0 else None,upper_half_gain_nll=upper,qualifies=ok)
        if ok:passed.append((delta,k))
    return dict(choice=min(passed)[1] if passed else None,quarters=rows)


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
