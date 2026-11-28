"""First-block V/O phase experiment. Inputs and decision rules frozen before inference."""
import json
from io import BytesIO
import numpy as np
from .lazy_experts import bound_bytes
from .checkpoint_block import checkpoint_calls
from .mixtral_vo import stage
from . import mixtral_horizon as horizon

PANEL='695f24cec5dfe914646f973e2b51948258c48762d2e360e0fb29e9a1c4a5f32c'
GROUPS=(6,)+(1,)*8
ARMS=(22,33,32,44,42)
ORDER=(ARMS,ARMS[::-1],(32,42,22,44,33))


def choose(data):
    if data.shape!=(64,65) or data.dtype!=np.int64 or not 0<=data.min()<=data.max()<32000:
        raise ValueError('expected existing sealed WikiText test IDs')
    xs=data[[0,5,15,25,35,45,55],16:30].copy()
    if len(set(map(tuple,xs)))!=7:raise ValueError('duplicate context')
    return xs


def read_panel(folder,*,long_decode=False):
    info=json.loads(bound_bytes(folder/'protocol.json',PANEL,65536))
    data=np.load(BytesIO(bound_bytes(folder/'ids.npy',info['files']['ids'],65536)),allow_pickle=False)
    return horizon.choose(data) if long_decode else choose(data)


def depths(arm,pos,length=14):
    if (length not in (14,horizon.LENGTH) or arm not in (ARMS if length==14 else horizon.ARMS)
            or not (pos==0 or 6<=pos<length)):raise ValueError('invalid phase or position')
    return arm//10 if pos==0 else arm%10


def frames(rows,length=14):
    if length not in (14,horizon.LENGTH) or len(rows)!=length:raise ValueError('unexpected position count')
    pos=0
    for size in (GROUPS if length==14 else horizon.GROUPS):
        yield pos,rows[pos:pos+size]
        pos+=size


def packet_plan(arm,case,rows,layouts,packets,length=14):
    yield ('harpq_vo_case',arm,case)
    for pos,sub in frames(rows,length):
        yield ('harpq_moe_begin',arm,pos)
        for n,_ in checkpoint_calls(sub):
            for s in range(stage(n,depths(arm,pos,length))):
                for c in range(layouts[n].chunk_count):yield packets[n,s,c]
        yield ('harpq_moe_end',arm,pos)


def check_history(mixed,high,low,length=14):
    v,h,l=(a['value'] for a in (mixed,high,low))
    if (length not in (14,horizon.LENGTH) or v.ndim!=4 or v.shape[2]!=length or v.shape!=h.shape or v.shape!=l.shape or
        not all(np.array_equal(mixed['key'],a['key']) for a in (high,low)) or
        not np.array_equal(v[:,:,:6],h[:,:,:6]) or not np.array_equal(v[:,:,6:],l[:,:,6:]) or
        np.array_equal(h[:,:,:6],l[:,:,:6]) or np.array_equal(h[:,:,6:],l[:,:,6:])):
        raise ValueError('mixed KV not made of high-prefill and W4-decode segments')


def gate(high_misses,mixed_misses,high_bytes,mixed_bytes,high_ms,mixed_ms):
    h,m=np.asarray(high_ms),np.asarray(mixed_ms)
    if (not 0<=high_misses<=48 or not 0<=mixed_misses<=48 or min(high_bytes,mixed_bytes)<=0 or
        h.shape!=(3,) or m.shape!=(3,) or not np.isfinite([h,m]).all() or min(h.min(),m.min())<=0):
        raise ValueError('incomplete phase comparison')
    checks=dict(quality=mixed_misses<=high_misses+2,bytes=100*mixed_bytes<=98*high_bytes,
                latency=bool((100*m<=99*h).all()))
    return dict(checks=checks,**{'pass':all(checks.values())})
