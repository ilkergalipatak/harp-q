"""Fixed-history native MC1 qualification: the final label never enters a model."""
import numpy as np

PHYSICAL='96cd125b1e96d2b40e21b077e81956078ce017b252f19c9309096ea61acccb64'
LONG='badb8f00e0d3a0a44c04716dba5cd284614241fa560589a85027bc4aef0d13a1'
CASES=(('g2-h007-wiki','wiki',7),('g2-h007-play','play',7))


def replay_equal(a,b):
    """Only already-audited JSON scalars can differ by numerical scoring round-off."""
    if type(a)!=type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(replay_equal(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(replay_equal(x,y) for x,y in zip(a,b))
    if isinstance(a,float):return abs(a-b)<=1e-12
    return a==b


def remaining():
    from .mc1_deployment32 import ROWS
    return tuple((f'g2-h{i:03}-{k}',k,i) for i in ROWS[1:] for k in ('wiki','play'))


def decide(rows):
    from .mc1_deployment32 import decision
    roster=(*CASES,*remaining())
    if set(rows)!={t for t,_,_ in roster} or any(rows[t]['row']!=i or
            rows[t]['spans']['decode']['targets']!=48 for t,_,i in roster):
        raise ValueError('no missing or substituted decode rows')
    sources={k:decision([rows[t]['spans']['decode']['delta'] for t,source,_ in roster if source==k])
             for k in ('wiki','play')}
    return dict(sources=sources,targets=3072,advance=all(s['pass'] for s in sources.values()))


def study_inputs(row):
    a=np.asarray(row)
    if a.shape!=(65,) or a.dtype.kind not in 'iu' or a.min()<0 or a.max()>=32000:
        raise ValueError('expected exactly one sealed 65-ID row')
    return a[:64].tolist()


def q4_batches(row):
    ids=study_inputs(row)
    return [ids[:16]]+[[t] for t in ids[16:]]


def verify_history_calls(calls):
    from .down_generation import verify_calls
    if len(calls)!=49*32:raise ValueError('require one prefill and 48 full decode forwards')
    return sum(verify_calls(calls[i:i+32],1) for i in range(0,len(calls),32))


def price_decode(choices,all_miss):
    a=np.asarray(choices)
    if a.shape!=(32,472) or a.dtype.kind not in 'iu' or a.min()<0 or a.max()>=3584:
        raise ValueError('invalid single-token selected pages')
    diff=np.diff(np.sort(a.astype('i4'),axis=1),axis=1)
    if (diff==0).any() or len(all_miss)!=2 or any(type(v)!=int or v<0 for v in all_miss):
        raise ValueError('duplicate pages or invalid independently priced baseline')
    # Each layer replaces the single shared slot. Decode revisits no layer consecutively.
    return dict(file_h2d=list(all_miss),hits=0,misses=32,read_requests=int(32+(diff!=1).sum()))
