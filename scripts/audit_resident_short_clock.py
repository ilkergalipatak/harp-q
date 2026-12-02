"""Rebuild two periods of the fully resident Q4_K_M feasibility clock on WSL."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from audit_first_use_language import CAL_INPUT, GPU, H, read
from harpq.mixtral_wsl import verify_admission
from harpq.resident_short_clock import decode_times


def audit(root,inputs):
    assert H(inputs)==CAL_INPUT
    ids=np.fromfile(inputs,"<i8").reshape(64,64)
    times=[[],[]]
    boards,hosts,scopes,pins,banks=[],[],set(),{},{}
    for a in (0,1):
        for row in (range(16,20) if a==0 else range(19,15,-1)):
            p=root/f"{a}.{row}"
            v=read(p/"receipt.json")
            assert (v["period"],v["row"],v["gpu"],v["inputs"])==(a,row,GPU,CAL_INPUT)
            verify_admission(GPU,v["idle"])
            assert v["scope"] not in scopes
            scopes.add(v["scope"])
            assert v["wire"]==sha256(" ".join(map(str,ids[row])).encode()).hexdigest()
            ev=dict(t.split() for t in v["events"].splitlines())
            assert ev["oom"]==ev["oom_kill"]=="0" and 0<v["host"]<=4<<30
            hosts.append(v["host"])
            times[a].extend(decode_times((p/"native.log").read_text()))
            assert (p/"raw.f32").stat().st_size==64*32000*4
            assert np.isfinite(np.fromfile(p/"raw.f32","<f4")).all()
            files={n:H(p/n) for n in ("receipt.json","native.log","board.csv","raw.f32")}
            assert banks.setdefault(row,files["raw.f32"])==files["raw.f32"]
            pins[p.name]=files
            samples=[s.split(", ") for s in (p/"board.csv").read_text().splitlines() if s.strip()]
            assert samples and all(len(x)==2 and x[0]==GPU and x[1].isdecimal() for x in samples)
            boards.append(max(int(x[1]) for x in samples))
    return dict(ms=[np.quantile(t,[.5,.95]).tolist() for t in times],board_peak=max(boards),
                host_peak=max(hosts),raw=banks,receipts=pins)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study",type=Path)
    ap.add_argument("inputs",type=Path)
    a=ap.parse_args()
    print(json.dumps(audit(a.study,a.inputs),sort_keys=True,allow_nan=False))
