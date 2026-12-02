"""Audit the first high-token intervention against sealed mixed and homogeneous controls."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_first_use_language import CAL_INPUT, GPU, H, PINS, raw_q4, read, trace_targets
from harpq.kv_crossover import SOURCES, contrasts, verified_batch
from harpq.mixtral_wsl import verify_admission

OLD = "a40f65cf23da5552cf2e63bd1129325b5416316d718e6a52db0a9e636abba4f0"


def audit(a):
    assert H(a.language/"audit.json")==OLD
    old = read(a.language/"audit.json")
    f = a.study/"0.paired.json"
    prior = a.language/f.name
    assert H(prior)==old["receipts"][0] and old["controls"]==PINS
    base,r = read(prior),read(f)
    assert r["panel"]=="kv-crossover" and r["scope"]!=base["scope"]
    assert (r["arm"],r["block"],r["gpu"],r["inputs"])==("paired",0,GPU,CAL_INPUT)
    assert (r["high"],r["low"])==(H(a.twin/"identity.json"),H(a.twin/"low_identity.json"))
    assert all(r[k]==base[k] for k in ("arm","block","inputs","gpu","common","cold","initial","high","low"))
    verify_admission(GPU,r["idle"])
    assert read(a.study/"guard.0.paired.json")==dict(arm="paired",block=0,receipt=H(f),
                                                    opened=["common.pack","coupled.pack"])
    events = dict(l.split() for l in r["events"].splitlines())
    assert events["oom"]==events["oom_kill"]=="0" and 0<r["host"]<=4<<30 and 0<r["device"]<=16<<30
    assert [v["row"] for v in r["rows"]]==list(range(0,64,8))
    assert H(a.inputs)==CAL_INPUT
    ids = np.fromfile(a.inputs,"<i8").reshape(64,64)
    ref = {}
    for k in ("high","middle","q4"):
        root = getattr(a,k)
        path = root/"result.json"
        assert H(path)==PINS[k]
        v = read(path)
        scores = root/("q4.npz" if k=="q4" else "graph.npz")
        assert v["inputs"]==CAL_INPUT and H(scores)==v["output"]
        with np.load(scores,allow_pickle=False) as z:
            ref[k] = trace_targets(z["lz"],z["known"])
        if k=="q4":
            raw_q4(root,ids,v["parts"],ref[k])
    parts = []
    for row,orig in zip(r["rows"],base["rows"],strict=True):
        observed = verified_batch(row,orig)
        start = row["row"]
        for s,k in (("L","middle"),("H","high")):
            losses = np.array([step[6] for step in row["prefix"][s]]).T
            np.testing.assert_allclose(losses,ref[k][start:start+8,:3],rtol=0,atol=.008)
        np.testing.assert_allclose(observed["LL"],ref["middle"][start:start+8,3],rtol=0,atol=.008)
        np.testing.assert_allclose(observed["HH"][:,:4],ref["high"][start:start+8,3:7],rtol=0,atol=.008)
        parts.append(observed)
    cells = {k:np.concatenate([u[k] for u in parts]) for k in SOURCES}
    return dict(contrasts=contrasts(cells,ref["q4"][:,3:]),host=r["host"],device=r["device"],
                receipt=H(f),batches=len(parts),prior=H(prior))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study","language","twin","inputs","q4","middle","high"):
        parser.add_argument("--"+key,type=Path,required=True)
    print(json.dumps(audit(parser.parse_args()),sort_keys=True,allow_nan=False))
