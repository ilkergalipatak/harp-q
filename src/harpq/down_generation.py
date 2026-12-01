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


def check_lane_calls(calls,lanes):
    if lanes not in (1,2):raise ValueError('expected physical active lane count')
    if len(calls)!=32*lanes:raise ValueError('missing MC1 invocation')
    for j in range(lanes):verify_calls(calls[j::lanes],1)
    return len(calls)


def paired_controls(root,down):
    from .integrity import sha256_file
    study=down/'replicate-midpoint-v1'
    pin='1c59e8250c9ed0d7bb9dc88e059fa582687845a9309e3a170139e662d588495e'
    v=json.loads(bound_bytes(study/'verified.json',pin,1<<20))
    if (v['horizon']!=4 or v['prompt_row']!=256 or v['pack']!=PACK or v['fused']!=FUSED
            or not v['vs_issued_passed'] or v['vs_final_passed'] or v['passed']
            or v['physical_exact']!={'wiki':True,'play':True}
            or sha256_file(study/'receipts.sha256')!=v['ledger']):
        raise ValueError('wrong MC1 physical controls; no clock admission')
    return study,v,midpoint_files(root/'panels/ids.npy',root/'second-source-score-v1/panels/ids.npy'),pin


def reuse_result(serial,paired,*,delayed=False):
    savings=[a-b for a,b in zip(serial['file_h2d'],paired['file_h2d'],strict=True)]
    ok=(all(r['exact']==[True,True] and r['tokens']==8 and r['mc1_projections']==256 and
            r['file_h2d']==[n+r['optional']+r['embedding'] for n in r['mandatory']]
            for r in (serial,paired))
        and (serial['traversals'],paired['traversals'])==(8,6 if delayed else 4)
        and all(serial[k]==paired[k]>0 for k in ('optional','embedding'))
        and len(savings)==2 and min(savings)>0 and serial['guest']>paired['guest'])
    return dict(advance=ok,saved_file_h2d=savings,guest_saved=serial['guest']-paired['guest'])


def delay_bill(offset,cold,warm,private):
    """Two four-emission histories, second catches up before equal-position coalescing."""
    if (type(offset)!=int or not 0<=offset<=4 or len(cold)!=2 or len(warm)!=2
            or any(type(x)!=int or x<0 for x in (*cold,*warm,private))):
        raise ValueError('expected two traffic counters and a registered release offset')
    traversals=offset*2+(4-offset)
    return dict(traversals=traversals,file_h2d=[c+(traversals-1)*w+private for c,w in zip(cold,warm,strict=True)])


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
