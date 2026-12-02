"""Prospective cold-row diagnostic. Down columns are not addressable parent frames."""
import numpy as np
from hashlib import sha256
from .v4_prefix import BOOK,open_frame

SKIPS=(0,8,16,32,48)
FRAME=37*4096
BODY=36*4096
PROBES=((0,16),(16,32))


def parent_body(n,k,raw,pin,crc):
    if not 0<=k<112 or len(raw)!=FRAME or sha256(raw).digest()!=pin:raise ValueError('untrusted parent')
    book=bytes.fromhex(BOOK)
    return open_frame(raw,n,128*k,0,0,book,book,BODY,crc)


def keep_for(g,skip):
    a=np.asarray(g)
    if skip not in SKIPS or a.shape!=(112,128) or not np.isfinite(a).all():
        raise ValueError('invalid SiLU gate or omission count')
    rank=np.argsort(-np.square(a.astype('f8')).sum(1),kind='stable')
    return sorted(map(int,rank[:112-skip]))


def spans(ids):
    ids=list(ids)
    if not ids or any(type(v)!=int or not 0<=v<112 for v in ids) or ids!=sorted(set(ids)):
        raise ValueError('need sorted, unique physical IDs')
    out=[]
    for v in ids:
        if out and sum(out[-1])==v:
            a,b=out[-1];out[-1]=(a,b+1)
        else:out.append((v,1))
    return out


def bill(skip,gib):
    if skip not in SKIPS or gib not in (2,4):raise ValueError('unexpected placement')
    return dict(up_guest_saved=(31 if gib==2 else 0)*skip*FRAME,up_h2d_saved=32*skip*BODY,down_saved=0)


def quality_gate(loss):
    if set(loss)!=set(SKIPS) or any(v.shape!=(32,64) or not np.isfinite(v).all() or v.min()<0 for v in loss.values()):
        raise ValueError('incomplete calibration')
    draws=np.random.default_rng(620591).integers(0,32,(20000,32));rows={};picked=None
    for s in SKIPS[1:]:
        d=(loss[s]-loss[0])[:,16:].mean(1);halves=100*np.expm1(d.reshape(2,16).mean(1))
        upper=100*float(np.expm1(np.quantile(d[draws].mean(1),1-.05/4)))
        ok=upper<=1 and halves.max()<=1 and bill(s,4)['up_h2d_saved']>=64<<20
        if ok:picked=s
        rows[str(s)]=dict(ppl_pct=100*float(np.expm1(d.mean())),upper_pct=upper,
                          halves_pct=halves.tolist(),wins=int((d<0).sum()),eligible=bool(ok))
    return dict(choice=picked,arms=rows)
