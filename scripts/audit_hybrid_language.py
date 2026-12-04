"""Independently reconcile both complete G33 artifacts before reporting paired loss."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from hybrid_language import compare


def checked(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("wrong identity: "+str(path.name))
    return raw


def audit(w, fit, rule, seal):
    from score_hybrid_language import FIT, CAP, QUOTAS
    pins = json.loads(checked(fit/"fit.json",FIT))["arrays"]
    f = np.load(BytesIO(checked(fit/"fixed.npy",pins["fixed"])),allow_pickle=False)
    price = np.load(BytesIO(checked(fit/"price.npy",pins["price"])),allow_pickle=False)
    checked(w/"panel/seal.json",seal); checked(w/"source.sha256",rule)
    recs, loss, masks = [], [], []
    for arm in ("fixed","hybrid"):
        d = w/arm
        r = json.loads((d/"result.json").read_text())
        assert (r["arm"],r["fit"],r["rule"],r["seal"],r["cap"],r["layers"],r["targets"],r["projections"]) == (
            arm,FIT,rule,seal,CAP,32,1008,224)
        recs.append(r)
        loss.append(np.load(BytesIO(checked(d/"loss.npy",r["loss"])),allow_pickle=False))
        m = np.load(BytesIO(checked(d/"mask.npy",r["mask"])),allow_pickle=False)
        assert m.dtype==bool and m.shape==(1008,32,14) and (m[:,::2]==f[::2]).all()
        assert arm!="fixed" or (m==f).all()
        assert ((m*price).sum((1,2))==CAP).all()
        assert all((m[:,p::2].sum((1,2))==n).all() for p,n in enumerate(QUOTAS))
        union = m.any(0)
        reads = [448,224+int(union[1::2].sum()),int(union[::2].sum())]
        assert r["stage_reads"]==reads and r["packet_bytes"]==sum(x*y for x,y in zip(reads,(2621440,1114112,983040)))
        masks.append(m)
    assert all(recs[0][k]==recs[1][k] for k in ("gpu","torch","cuda","gguf","lib","common"))
    result = dict(**compare(*loss),seal=seal,rule=rule,gpu=recs[0]["gpu"],targets=1008,
         budget=CAP,odd_changed_positions=int((masks[0]!=masks[1]).any((1,2)).sum()),
         odd_substitutions=int((masks[1]&~masks[0]).sum()),
         arms=[sha256((w/a/"result.json").read_bytes()).hexdigest() for a in ("fixed","hybrid")])
    with (w/"decision.json").open("x") as out:
        print(json.dumps(result,sort_keys=True,allow_nan=False),file=out)
    print(json.dumps(result,sort_keys=True),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for name in ("work","fit"): ap.add_argument(name,type=Path)
    ap.add_argument("rule"); ap.add_argument("seal")
    a=ap.parse_args()
    if not __debug__: raise RuntimeError("assertions required")
    audit(a.work,a.fit,a.rule,a.seal)
