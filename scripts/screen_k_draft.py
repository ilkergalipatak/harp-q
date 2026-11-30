"""Read only sealed own-history outputs. Shared truth tokens would leak the answers."""
import argparse
import json
from pathlib import Path

from audit_k_tail import bounded,need,npfile
from harpq.anchor_wire import encode_request,score_events
from harpq.k_draft_screen import screen
from harpq.k_requests import PANEL
from launch_k_wire import AUTH_SHORT,CURVE_PARENT

ORIGINAL="e3c6a16aeeed16d8f8fca45381898a643a1522b253294ee576d89f804e9dfb07"


def audit(root, panel, seal):
    proof=bounded(root/"audit.json",seal);ids=npfile(panel,PANEL)
    if seal==ORIGINAL and proof["short"]==CURVE_PARENT:rows=(0,2)
    elif proof["short"]==AUTH_SHORT:rows=(1,3)
    else:raise ValueError("unrecognized measured study")
    need(proof["summary"]["score_pass"],"failed target oracle")
    cases={}
    for row in rows:
        paths=[]
        for rep in (0,1):
            tag=f"v{rep}-g2-r{row}-own-packet"
            rec=proof["records"][tag]
            raw=bounded(root/"wire"/tag/"stream/raw.json",rec["raw"])
            req=encode_request(ids[row].tolist(),48,"own")
            need(raw["request"]==req and raw["mode"]=="own" and raw["row"]==row,"wrong real request")
            clock=score_events(raw["launch"],raw["events"],req,"own")
            need(clock["tokens"]==rec["tokens"] and clock["stop"]==rec["stop"],"changed selections")
            paths.append(clock["tokens"])
        need(paths[0]==paths[1],"repeat disagreement")
        cases[f"r{row}"]=screen(ids[row,:16].tolist(),paths[0])
    return dict(source=seal,history="own",policy="latest-disjoint-bigram-suffix/max2",
                cases=cases,candidate=all((x["ideal_sweep_reduction"] or 0)>=.10 for x in cases.values()),
                latency_measured=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("panel",type=Path);p.add_argument("seal")
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
