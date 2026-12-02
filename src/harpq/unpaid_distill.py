"""Private rank-eight unpaid-up study, not a reader for released V4 packets."""
from itertools import product
from struct import Struct
import numpy as np

HEAD=Struct('<8sHH32s')
GRID={'local':(1.,)*4, **{''.join(map(str,b)):tuple(.5+v for v in b) for b in product((0,1),repeat=4)}}


def encode(i,j,parent,b,c):
    if not 0<=i<32 or not 0<=j<112 or len(parent)!=32 or (b is None)!=(j>=64):
        raise ValueError('invalid basis shard or identity')
    for x,shape in [(c,(128,8))]+([] if b is None else [(b,(64,8))]):
        if x.shape!=shape or x.dtype!=np.dtype('<f2') or not np.isfinite(x).all():raise ValueError('invalid factor')
    return HEAD.pack(b'HQDIST01',i,j,parent)+c.tobytes()+(b.tobytes() if b is not None else b'')


def decode(raw,i,j,parent):
    size=HEAD.size+2048+(1024 if j<64 else 0)
    if len(raw)!=size or HEAD.unpack_from(raw)!=(b'HQDIST01',i,j,parent):raise ValueError('wrong factor record')
    c=np.frombuffer(raw,'<f2',count=1024,offset=HEAD.size).reshape(128,8)
    b=np.frombuffer(raw,'<f2',count=512,offset=HEAD.size+2048).reshape(64,8) if j<64 else None
    if encode(i,j,parent,b,c)!=raw:raise ValueError('noncanonical record')
    return b,c


def rows(a):
    v=np.asarray(a,'f8')
    if v.shape!=(16,) or not np.isfinite(v).all() or (v<0).any():raise ValueError('bad per-history KL')
    return v


def fit_choice(losses):
    if set(losses)!=set(GRID):raise ValueError('incomplete fit')
    return min(GRID,key=lambda k:rows(losses[k]).mean())


def gate(base,local,new):
    b,l,y=map(rows,(base,local,new))
    if b.min()<=0 or l.min()<=0:raise ValueError('undefined control ratio')
    draws=np.random.default_rng(620581).integers(0,16,(10000,16))
    def compare(v):
        delta=y-v
        return dict(ratio=float(y.mean()/v.mean()),halves=(y.reshape(2,8).mean(1)/v.reshape(2,8).mean(1)).tolist(),
                    upper=float(np.quantile(delta[draws].mean(1),.95)))
    baseline=compare(b);control=compare(l)
    return dict(base=baseline,local=control,advance=bool(baseline['ratio']<=.99 and
                max(baseline['halves'])<1 and baseline['upper']<0 and control['ratio']<1 and control['upper']<0))


def paired_nll(y,b):
    y,b=map(lambda v:np.asarray(v,'f8'),(y,b))
    if any(v.shape!=(16,47) or not np.isfinite(v).all() or v.min()<0 for v in (y,b)):
        raise ValueError('only positions 16..62 have an in-input next token')
    d=(y-b).mean(1);draws=np.random.default_rng(620582).integers(0,16,(10000,16))
    return dict(histories=16,tokens=752,mean_nats=float(d.mean()),wins=int((d<0).sum()),
                relative_ppl_pct=float(100*np.expm1(d.mean())),ci95=np.quantile(d[draws].mean(1),[.025,.975]).tolist(),
                halves=d.reshape(2,8).mean(1).tolist())
