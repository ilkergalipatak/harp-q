"""Placement-only lower bound for the fixed dense prefixes; not an SSD speed estimate."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from audit_qresident import layout,capacity,choose_slots,expected_step,read,require
from audit_qsmall import PRIOR
from harpq.anchor_residency import sizes
from harpq.qsmall import spill_floor


def capacity_report(anchor,swap,prev):
    idx,plan=layout(anchor,swap);g,r,_=capacity("small","row")
    slots=choose_slots(idx,plan,g,r)
    costs={n:sizes(v,plan[n]) for n,v in idx.items()}
    framed=Counter();payload=Counter();counts=Counter()
    for n,(file,body) in costs.items():
        if n not in slots:
            role=n.rsplit(".",1)[-1];framed[role]+=file;payload[role]+=body;counts[role]+=1
    total=sum(v[1] for v in costs.values());floor=spill_floor(total,g,r)
    read_bytes=sum(framed.values())
    prior=read(prev/"result.json",PRIOR)
    for p in prior["panels"].values():
        require(all(s["base"]==expected_step(idx,plan,slots,True) and s["base"][0]==read_bytes
                    and s["sources"]["disk"]==sum(counts.values()) for s in p["steps"][4:]))
    require(0<floor<=sum(payload.values())<=read_bytes)
    return dict(fixed_prefix_compact_bytes=total,gpu_slot_cap=g,ram_slot_cap=r,mandatory_payload_floor=floor,
                mandatory_framed_reads=read_bytes,unavoidable_fraction=floor/read_bytes,
                framed_by_role=dict(framed),payload_by_role=dict(payload),misses_by_role=dict(counts),
                gb_s_for_31ms_at_floor=floor/.031/1e9)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("anchor","swap","previous"):p.add_argument(k,type=Path)
    a=p.parse_args();print(json.dumps(capacity_report(a.anchor,a.swap,a.previous),sort_keys=True))
