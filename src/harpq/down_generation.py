"""Qualified down-only MC1 wire, at the unchanged physical packet budgets."""
import json
from .anchor_native import CompactReader
from .lazy_experts import bound_bytes
from .mistral_cell_pack import projection_scope, wire_name

PACK='3a5d5ba9f8701b33a0b59f5533edcf98b478d33354818a5581914e34371f7143'
FUSED='d9d8c6c812ab274145f5ea67de01600cc4f3fb4f982e0d010c17ef9abc0a8461'
DOWNS,SHAPE=projection_scope('down')


def midpoint(wiki,play):
    import numpy as np
    panels={'wiki':wiki,'play':play}
    if any(a.shape!=(512,65) or a.dtype!=np.int64 for a in panels.values()):
        raise ValueError('expected the original confirmation panels')
    prior={tuple(a[0,:16]) for a in panels.values()}
    pair={k:a[256,:16].tolist() for k,a in panels.items()}
    prompts=set(map(tuple,pair.values()))
    if len(prompts)!=2 or prompts & prior or any(not 0<=t<32000 for ids in prompts for t in ids):
        raise ValueError('duplicate or invalid midpoint prompt; do not redraw')
    return pair


def midpoint_files(wiki,play):
    from .physical_cohort import panel
    return midpoint(panel(wiki,'wiki'),panel(play,'play'))


def transfer_floor(history,pages,row,slots,actual):
    """Optimistic single-token byte floor; allow ideal cache placement even for leaves."""
    if (not history or len({r[0] for r in history})!=len(history) or
            any(type(r[3]) is not int or r[3]<=0 for r in history) or
            any(type(n) is not int or n<0 for n in (pages,row,slots,actual))):
        raise ValueError('need distinct projection payloads and nonnegative byte counts')
    demand=sum(r[3] for r in history)+pages+row
    floor=max(0,demand-slots)
    if not floor<=actual<=demand:raise ValueError('observed bytes contradict the one-pass workload')
    return dict(unique_demand=demand,weight_slots=slots,floor=floor,actual=actual,
                placement_headroom=actual-floor)


def checked_down(original,candidate):
    if set(candidate)!=DOWNS or not DOWNS<=original.keys() or any(
            m['shape']!=SHAPE or m['shape']!=original[n]['shape'] or
            m['size']!=original[n]['size'] for n,m in candidate.items()):
        raise ValueError('down-only substitution changed tensor set, shape or byte budget')
    return candidate


def load_down(packs,original):
    m=json.loads(bound_bytes(packs/'mc1.json',PACK,65536))
    if m['format']!='MC1' or any((packs/(n+'.0')).exists() for n in DOWNS):
        raise ValueError('MC1-only scope with no original down weights required')
    return checked_down(original,m['matrices'])


def dispatch_name(logical):
    return wire_name(logical) if logical in DOWNS else logical


class MixedReader(CompactReader):
    frame_name=staticmethod(dispatch_name)


def verify_calls(calls,forwards):
    ordered=[[i,4 if i in (1,24,29,30) else 3] for i in range(32)]
    if type(forwards)!=int or not 1<=forwards<=4 or calls!=ordered*forwards:
        raise ValueError('missing or changed down acquisition')
    return len(calls)


def issued_rows(step,width):
    if type(step)!=int or step not in range(4) or width!=16+step:
        raise ValueError('expected original growing full-history shapes')
    return slice(0 if not step else width-1,width)


def cohort_forecast(key,original,candidate,q4):
    import numpy as np
    from .physical_cohort import draw,forecast
    rows=draw(key)
    old,new,external=(np.asarray(v,dtype='f8') for v in (original,candidate,q4))
    if any(v.shape!=(512,) or not np.isfinite(v).all() or v.min()<0 for v in (old,new,external)):
        raise ValueError('three complete 512-window loss vectors required')
    return {name:forecast((v-external)[rows]) for name,v in [('original',old),('candidate',new)]}
