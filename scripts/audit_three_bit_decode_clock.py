"""Audit private clock receipts without opening scores or weight files."""
import argparse
import json
from pathlib import Path

from harpq.integrity import sha256_file
from harpq.paired_decode_clock import check_generation, summarize


def audit(study, self_fed=False):
    read = lambda p: json.loads(p.read_bytes())
    done = read(study/"done.json")
    events = {k:int(v) for k,v in (s.split() for s in done["events"].splitlines())}
    if (done["gpu"]!="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
            or not 0<done["host"]<=4<<30 or not 13934542848<=done["device"]<=16<<30
            or events["oom"] or events["oom_kill"]):
        raise ValueError("wrong GPU, memory admission, or OOM")
    from harpq.mixtral_wsl import verify_admission
    verify_admission(done["gpu"], done["idle"])
    measured = []
    for row in ((-1,0,1) if self_fed else (-1,0,1,2,3)):
        for arm in (("harp","static") if row%2 else ("static","harp")):
            rec = read(study/f"{row}.{arm}.json")
            if (rec["scope"]!=done["scope"] or rec["arm"]!=arm
                    or rec["row"]!=(4 if row<0 else (5+row if self_fed else row)) or rec["warm"]!=(row<0)
                    or rec["common"]!=13934542848 or rec["peak"]>done["device"]
                    or (not self_fed and len(rec["steps"])!=9)):
                raise ValueError("wrong run/arm/order or missing warmup")
            if self_fed:
                check_generation(rec,arm,warm=row<0)
            if row>=0:
                measured.append(rec)
    if self_fed:
        return {"done":sha256_file(study/"done.json"),"generated":sum(len(b["steps"]) for b in measured),
                "max_logit_error":max(b["max_error"] for b in measured)}
    return {"done":sha256_file(study/"done.json"),"timings":summarize(measured)}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("--self-fed",action="store_true")
    args=p.parse_args()
    print(json.dumps(audit(args.study,args.self_fed),sort_keys=True))
