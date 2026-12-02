"""Post-hoc storage geometry only; does not execute or qualify the alternate depths."""
import argparse
import json
from pathlib import Path
from audit_rank_budget import read, MANIFEST, admission_limits
from harpq.anchor_residency import choose_slots, sizes
from harpq.fallback_history import depth
from harpq.ram_parents import PREFIX_CASES, screened_depth, parent_floor


def screen(manifest):
    index=read(manifest,MANIFEST)['matrices'];out={}
    for case in PREFIX_CASES:
        plan={n:screened_depth(n,depth(n),case) for n in index}
        inventory={n:sizes(m,plan[n]) for n,m in index.items()}
        compact=sum(s for _,s in inventory.values());caps={}
        for g in (2,4):
            gpu,ram,_=admission_limits(g);gpu-=8<<20;ram-=8<<20
            slots=choose_slots(index,plan,gpu,ram)
            framed=sum(f for n,(f,_) in inventory.items() if n not in slots)
            lower=parent_floor(compact,gpu,ram)
            if framed<lower:raise ValueError('impossible residency')
            caps[g]=dict(ideal_compact=lower,placed_framed=framed)
        out[case]=dict(compact=compact,caps=caps)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest',type=Path)
    print(json.dumps(screen(p.parse_args().manifest),sort_keys=True))
