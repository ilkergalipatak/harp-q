"""Strict full-vocabulary paired check, independent of the native runtime."""
import numpy as np


def step_inputs(history, step, native):
    return tuple(history) if step==0 or not native else tuple(history[-1:])


def projection_ledger(index, plan, order, traffic):
    if len(set(order))!=len(order) or set(order)!=set(plan) or len(traffic)!=len(order):
        raise ValueError('incomplete or duplicate projection')
    reads=h2d=0
    for name,actual in zip(order,traffic,strict=True):
        m=index[name];r,c=m['shape'];d=plan[name]
        sizes=[r//128*((120+(34 if i==0 else 32)*c+4095)//4096*4096) for i in range(4)]
        file=sum(sizes[:d]);payload=r*c//64+r*c*d//4
        if sizes!=m['size'] or list(actual)!=[name,d,file,payload] or d not in (1,2,3,4):
            raise ValueError('wrong stage, order, framed read or compact H2D')
        reads+=file;h2d+=payload
    return [reads,h2d]


def check_scores(native, reference):
    a,b=native,reference
    if (a.shape!=b.shape or a.ndim!=2 or not len(a) or a.shape[1]!=32000 or
            any(v.dtype!=np.float32 or not np.isfinite(v).all() for v in (a,b))):
        raise ValueError('incomplete or invalid comparison')
    err=np.abs(a.astype('f8')-b);bound=.002+.002*np.abs(b.astype('f8'))
    if np.any(err>bound) or not np.array_equal(a.argmax(1),b.argmax(1)):
        raise ValueError(f'logit/argmax gate failed: worst normalized error {np.max(err/bound)}')
    return dict(positions=len(a),max_abs=float(err.max()),max_tolerance_fraction=float(np.max(err/bound)))
