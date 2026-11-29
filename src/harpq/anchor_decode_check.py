"""Strict full-vocabulary paired check, independent of the native runtime."""
import numpy as np


def step_inputs(history, step, native):
    return tuple(history) if step==0 or not native else tuple(history[-1:])


def projection_ledger(index, plan, order, traffic):
    return resident_ledger(index,plan,order,traffic,['disk']*len(order),{},False)


def resident_ledger(index, plan, order, traffic, sources, slots, warm):
    if (len(set(order))!=len(order) or set(order)!=set(plan) or len(traffic)!=len(order)
            or len(sources)!=len(order) or set(slots)-set(order)):
        raise ValueError('incomplete or duplicate projection')
    reads=h2d=0
    for name,actual,source in zip(order,traffic,sources,strict=True):
        m=index[name];r,c=m['shape'];d=plan[name]
        sizes=[r//128*((120+(34 if i==0 else 32)*c+4095)//4096*4096) for i in range(4)]
        file=sum(sizes[:d]);payload=r*c//64+r*c*d//4
        tier=slots[name][0] if name in slots and warm else 'disk'
        if source!=tier or tier not in ('disk','ram','gpu'):
            raise ValueError('unexpected projection source')
        if tier!='disk':file=0
        if tier=='gpu':payload=0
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
