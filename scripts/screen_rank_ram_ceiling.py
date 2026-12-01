"""Warm upper bound vs the *actual* RAM placement; fixed GPU slots and up reader."""
import argparse
import json
from math import ceil
from pathlib import Path
from audit_fallback_decode_queue import WARM, arrays
from audit_fallback_history import (MANIFEST, admission_limits, check_queue, choose_slots, depth,
    position_queue, read, sizes)
from audit_rank_budget import FIT, EXPECTED
from harpq.rank_ram_ceiling import fractional_savings


def screen(manifest, old):
    idx=read(manifest,MANIFEST)['matrices'];plan={n:depth(n) for n in idx}
    charge={n:sizes(m,plan[n]) for n,m in idx.items()}
    mode,pin=FIT['E'];p=old/'b1'/mode;r=read(p/'result.json',pin,8<<20);a=arrays(p,r)
    fixed=[]
    for t,st in zip(range(16,24),r['steps'][1:],strict=True):
        up=check_queue(a['up'][t],position_queue(st['up'],32,1,0))[0]
        body=0
        if len(st['down'])!=32:raise ValueError('missing down matrix')
        for row,(_,f,_) in zip(a['down'][t],st['down'],strict=True):
            if (len(set(row.tolist()))!=112 or f!=12288+112*65536):raise ValueError('wrong down quota')
            body+=f-12288
        fixed.append((st['row'],up,body,12288*32))
        if sum(fixed[-1])+sum(q[2] for q in st['base'])!=WARM['learned'][0]:
            raise ValueError('unreconciled widths')
    if len(set(fixed))!=1:raise ValueError('nonconstant charges')
    embedding,up,leaf,headers=fixed[0]
    out={}
    for gib in (2,4):
        g,h,_=admission_limits(gib);cap=h-(8<<20)
        slots=choose_slots(idx,plan,g-(8<<20),cap)
        if gib==2 and r['slots']!={n:list(v) for n,v in slots.items()}:raise ValueError('donor placement')
        candidates={n:(f,b) for n,(f,b) in charge.items() if slots.get(n,('',))[0]!='gpu'}
        resident=[n for n in candidates if n in slots];saved=sum(charge[n][0] for n in resident)
        base=sum(f for f,_ in candidates.values())-saved
        total=embedding+up+leaf+headers+base
        if total!=EXPECTED[gib,False][0]:raise ValueError('does not match the budget forecast')
        best=fractional_savings([(b,f) for f,b in candidates.values()]+[(leaf,leaf)],cap)
        delta=ceil(best-saved)+headers
        out[gib]=dict(warm_file=total,mandatory_file=base,embedding_file=embedding,up_file=up,
            down_bodies=leaf,down_headers=headers,usable_ram=cap,unused_ram=cap-sum(charge[n][1] for n in resident),
            already_saved=saved,oracle_extra_upper_bytes=delta,oracle_extra_upper_pct=100*delta/total,
            possible_five_percent=100*delta>=5*total)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest',type=Path);p.add_argument('old',type=Path)
    a=p.parse_args();print(json.dumps(screen(a.manifest,a.old),sort_keys=True,allow_nan=False))
