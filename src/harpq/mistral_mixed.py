"""Fixed protocol for whole-block promotion under equal third-stage byte costs."""
from contextlib import contextmanager, ExitStack
import numpy as np

from .chunk_codec import ChunkLayout
from .mistral_spec import names

TRAIN_SHA='e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7'
TEST_SHA='5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'
MODES=('w4','w6','cal8','stride8','cal16','stride16')
PROJECTIONS=frozenset(names(True)[0])


def frozen_windows(ids, count):
    a=np.asarray(ids)
    if (a.ndim!=1 or a.dtype.kind not in 'iu' or count not in (16,32) or len(a)<count*129):
        raise ValueError('invalid disjoint-window input')
    # Center one 129-ID window in every equal-width stratum. No cherry picking.
    starts=[((2*i+1)*len(a))//(2*count)-64 for i in range(count)]
    return starts,np.stack([a[s:s+129] for s in starts]).astype('<i8')


def choose_blocks(w4, w6, k):
    a,b=np.asarray(w4),np.asarray(w6)
    if (k not in (8,16) or a.shape!=(32,16) or b.shape!=a.shape or
            not all(np.isfinite(x).all() and (x>=0).all() for x in (a,b))):
        raise ValueError('invalid calibration errors or budget')
    gains=(a-b).mean(axis=1)
    # Fixed cardinality keeps calibrated/stride controls exactly cost matched.
    return sorted(sorted(range(32),key=lambda i:(-gains[i],i))[:k])


def precision(name, blocks):
    if name not in PROJECTIONS: raise ValueError('unknown projection')
    return 3 if int(name.split('.')[2]) in blocks else 2


def budget_arm(limit, fully_resident, eligible):
    """Pinned Mistral + disjoint 256/256 MiB selective-base plan only.

    Choose the largest trained tier fitting application O_DIRECT bytes per
    forward, not a NAND, deadline, latency, or whole-process memory guarantee.
    """
    if type(limit) is not int or limit<0 or type(fully_resident) is not bool:
        raise ValueError('invalid direct-read budget or occupancy')
    eligible=tuple(eligible)
    if not eligible or len(set(eligible))!=len(eligible) or set(eligible)-{'w4','cal8','cal16','w6'}:
        raise ValueError('explicit eligible precision tiers required')
    for arm,count in [('w6',32),('cal16',16),('cal8',8),('w4',0)]:
        reads=(64+count)*59310080-503316480*fully_resident
        if arm in eligible and reads<=limit:return arm,reads
    raise ValueError('no eligible precision fits the current direct-read budget')


def paired_quality(cal,stride,w4):
    arrays=[np.asarray(x,dtype='f8') for x in (cal,stride,w4)]
    if any(x.shape!=(32,) or not np.isfinite(x).all() for x in arrays):
        raise ValueError('expected paired losses for 32 windows')
    delta,base=arrays[0]-arrays[1],arrays[0]-arrays[2]
    return dict(passed=bool(delta.mean()<0 and base.mean()<0),wins_vs_stride=int((delta<0).sum()),
                delta_mean_nll_vs_stride=float(delta.mean()),delta_mean_nll_vs_w4=float(base.mean()),
                window_delta_vs_stride=delta.tolist())


@contextmanager
def block_schedule(layers,state,selected):
    """Apply verified 4/6-bit decisions on demand; never preload an extra stage."""
    selected=tuple(selected)
    if (len(layers)!=32 or any(type(i) is not int or not 0<=i<32 for i in selected)
            or len(set(selected))!=len(selected)):
        raise ValueError('invalid Mistral block policy')
    original=state.prefix
    with ExitStack() as stack:
        stack.callback(setattr,state,'prefix',original)
        for i,layer in enumerate(layers):
            def enter(_module,_args,p=3 if i in selected else 2):
                state.prefix=p
            stack.callback(layer.register_forward_pre_hook(enter).remove)
        yield


def stage_costs(entries):
    if len(entries)!=224 or {e['id'] for e in entries}!=PROJECTIONS:
        raise ValueError('incomplete catalog')
    totals=[[0,0,0] for _ in range(32)]
    for e in entries:
        layout=ChunkLayout(tuple(e['original_shape']),e['group_size'],e['total_stage_count'],e['chunk_tile_columns'])
        if layout.stage_count!=4: raise ValueError('unavailable precision')
        total=totals[int(e['id'].split('.')[2])]
        for c in layout.chunks():
            total[0]+=1; total[1]+=c.logical_bytes; total[2]+=c.physical_bytes
    costs=list(map(tuple,totals))
    if len(set(costs))!=1: raise ValueError('equal-cost block selector requires equal stage costs')
    return costs
