"""Same-cap cache ceiling versus one past-only prior, on authenticated existing ranks."""
import argparse
import json
from pathlib import Path
import numpy as np

from audit_live_funded import check
from audit_v4_reuse import traces
from audit_v4_service_profile import PINS
from harpq.channel_bands import LEAF
from harpq.integrity import sha256_file
from harpq.v4_adaptive_dictionary import causal_hits,oracle_hits
from harpq.v4_residual_cache import KEYS,capacity,leaf_ids,fit_hot
from audit_v4_reuse_physical import HOT

CAP=capacity(8)['slots']


def cost(h):
    return 8192+(2944-h)*LEAF


def compare(base,new):
    b=cost(base).mean(1);n=cost(new).mean(1);delta=n-b
    boot=np.random.default_rng(620533).integers(0,64,(10000,64))
    return dict(base_B=float(b.mean()),trial_B=float(n.mean()),
                halves=[float(1-y.mean()/x.mean()) for x,y in zip(np.split(b,2),np.split(n,2),strict=True)],
                wins=int((delta<0).sum()),upper_delta_B=float(np.quantile(delta[boot].mean(1),.95)))


def audit(d,prev,live):
    a,c=[traces(d,prev,phase) for phase in ('screen','confirm')]
    check(sha256_file(d/'reuse-hot.bool')==HOT,'wrong fixed dictionary')
    hot=np.fromfile(d/'reuse-hot.bool','?')
    check(CAP==1791 and np.array_equal(hot,fit_hot(a,8)),'unreproduced A dictionary')
    prior=np.zeros(KEYS,'i8')
    for w in a:prior+=np.bincount(leaf_ids(w).ravel(),minlength=KEYS)
    def replay(w,adaptive):
        return causal_hits(leaf_ids(w).reshape(64,-1),prior,4096,CAP,adaptive)
    fixed=np.array([replay(w,False)[0][16:] for w in c])
    for row,pin in PINS.items():
        p=live/f'history-r{row}-auth-4-a-4-1/data/result.json'
        check(sha256_file(p)==pin and
              np.array_equal(cost(fixed[row]),[s['proc'] for s in json.loads(p.read_text())['steps'][16:]]),
              'different live guest-read reference')
    ceilings=[]
    for w in c:
        keys=leaf_ids(w);warm=np.unique(keys[:16]);later=keys[16:]
        roles=[x for token in later for layer in token for x in (layer[:20],layer[20:])]
        ceilings.append(np.array(oracle_hits(roles,warm,CAP,KEYS)).reshape(48,64).sum(1))
    ceiling=np.stack(ceilings)
    # A horizon optimum maximizes *total* hits, not necessarily every individual token.
    check((ceiling.sum(1)>=fixed.sum(1)).all() and (ceiling<=CAP).all(),'bad bound')
    report={'oracle_C':compare(fixed,ceiling),'eval_C':False}
    if min(report['oracle_C']['halves'])<.10:return report
    for name,panel in (('A',a),('C',c)):
        base=fixed if name=='C' else np.array([replay(w,False)[0][16:] for w in panel])
        alt=[replay(w,True) for w in panel];trial=np.array([h[16:] for h,e in alt])
        entry=compare(base,trial);entry['mean_evicted']=float(np.array([e[16:] for h,e in alt]).mean())
        report[name]=entry
        if name=='C':
            check((ceiling.sum(1)>=trial.sum(1)).all(),'causal policy exceeded horizon optimum')
            report['eval_C']=True;report['qualifies_live']=min(entry['halves'])>=.05 and entry['upper_delta_B']<0
        if min(entry['halves'])<.05:break
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('d','prev','live','out'):p.add_argument(k,type=Path)
    a=p.parse_args();r=audit(a.d,a.prev,a.live)
    with a.out.open('x') as f:json.dump(r,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
