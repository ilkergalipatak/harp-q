"""Rebuild observed-token NLLs and compare verified, private WSL calibration receipts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from harpq.conditional_up import CAL_INPUT
from harpq.integrity import sha256_file as H
from harpq.lane_residency import classify_live_trace, trace_targets
from harpq.mixtral_wsl import verify_admission
from harpq.static_lane_twin import first_use_bill
from harpq.qconfirm import check_placement

GPU = "GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
PINS = {"q4":"f2e4aa5cc32a074f416859c2a0018fe057f329677e33a7a10ff678eb1e2ef06d",
        "static":"7fe2985a704f324d1a878b5d8a832f42cf72b406cca11f4bdfc60c3db7a79670",
        "middle":"dbbc2e1e0ce6912f212f5d43ba043a716f9450b7747177bc5d4ec5c49b22c417",
        "high":"77323a882a4c1246ca8559fb23d759fa86bd37081d3edfafa2a84ad26eb3f640"}


def read(path):
    return json.loads(path.read_bytes())


def raw_q4(root, ids, parts, losses):
    for start, pins in zip((0,32),parts,strict=True):
        raw, log = root/f"part{start}.f32", root/f"part{start}.stderr"
        wire = " ".join(map(str,ids[start:start+32].ravel())).encode("ascii")
        assert [sha256(wire).hexdigest(),H(raw),H(log)]==pins and raw.stat().st_size==262144000
        check_placement({},33,log.read_text())
        slab = np.memmap(raw,"<f4","r",shape=(32,64,32000))
        for i, mat in enumerate(slab):
            x = mat[15:24].astype("f8")
            mx = x.max(1)
            val = mx+np.log(np.exp(x-mx[:,None]).sum(1))-x[np.arange(9),ids[start+i,16:25]]
            np.testing.assert_allclose(val,losses[start+i],rtol=0,atol=1e-12)


def observed(directory, arm, identities):
    f = directory/f"0.{arm}.json"
    v = read(f)
    assert read(directory/f"guard.0.{arm}.json")==dict(arm=arm,block=0,receipt=H(f),
                        opened=["common.pack","coupled.pack" if arm=="paired" else "twin.pack"])
    assert (v["arm"],v["block"],v["gpu"],v["inputs"],v["panel"])==(arm,0,GPU,CAL_INPUT,"language")
    verify_admission(GPU,v["idle"])
    assert (v["high"],v["low"])==identities
    assert (v["initial"],v["common"],v["cold"])==([0,0],13934542848,0)
    assert 0<v["host"]<=4<<30 and 0<v["device"]<=16<<30
    events = dict(l.split() for l in v["events"].splitlines())
    assert events["oom"]==events["oom_kill"]=="0"
    assert [r["row"] for r in v["rows"]]==list(range(0,64,8))
    rows, signatures = [], []
    for r in v["rows"]:
        assert len(r["steps"])==9
        losses = []
        for j,(step,vals,h,k,mb,c,guest) in enumerate(r["steps"]):
            _,_,paid,calls,_ = first_use_bill(arm,j)
            assert step==j and (mb<<20,c)==(paid,calls) and (r["row"]==0 or guest==paid)
            assert len(vals)==8 and all(re.fullmatch("[0-9a-f]{64}",s) for s in (h,k))
            signatures.append((h,k))
            losses.append(vals)
        rows.extend(np.asarray(losses).T)
    return v["scope"],signatures,np.asarray(rows),H(f)


def audit(a):
    assert H(a.inputs)==CAL_INPUT
    ids = np.fromfile(a.inputs,"<i8").reshape(64,64)
    identities = H(a.twin/"identity.json"),H(a.twin/"low_identity.json")
    p,t = (observed(a.study,k,identities) for k in ("paired","twin"))
    assert p[0]!=t[0] and p[1]==t[1] and np.array_equal(p[2],t[2])
    scores = dict(mixed=p[2])
    for k,pin in PINS.items():
        root = getattr(a,k)
        assert H(root/"result.json")==pin
        ref = read(root/"result.json")
        f = root/("q4.npz" if k=="q4" else "graph.npz")
        assert ref["inputs"]==CAL_INPUT and ref["output"]==H(f)
        with np.load(f,allow_pickle=False) as z:
            scores[k] = trace_targets(z["lz"],z["known"])
        if k=="q4":
            raw_q4(root,ids,ref["parts"],scores[k])
    return dict(**classify_live_trace(scores),controls=PINS,receipts=[p[3],t[3]],
                matched_batch_steps=len(p[1]),targets=int(p[2].size),positions=[15,23])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study","twin","inputs",*PINS):
        parser.add_argument("--"+name,type=Path,required=True)
    print(json.dumps(audit(parser.parse_args()),sort_keys=True,allow_nan=False))
