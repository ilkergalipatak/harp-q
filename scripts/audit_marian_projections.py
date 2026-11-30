"""Cross-check four stream replays on the actual input of each decoder projection."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_marian_bands import ARMS, SEAL, read, require
from harpq.integrity import sha256_file
from harpq.marian_audit import local_projection
from harpq.marian_bands import strongest


def audit(root, study_pin, replay_pins):
    import torch
    study = read(root/"audit.json", study_pin)
    seal = read(root/"core/seal.json", SEAL)
    require(sha256_file(root/"core/shared.pt") == seal["shared"], "shared pin")
    state = torch.load(root/"core/shared.pt", map_location="cpu", weights_only=True, mmap=True)
    result = {}
    for arm, pin in zip(("dynamic","full","missing","static"), replay_pins, strict=True):
        d=root/(arm+"-projection"); ref=root/(arm+"-run")
        a = read(d/"result.json", pin)
        orig = read(ref/"result.json", study["pins"][ARMS.index(arm)])
        require(sha256_file(d/"projections.npz")==a.pop("projections"), "trace sha")
        require(orig==a and sha256_file(d/"logits.npy")==a["logits"], "instrumented replay diverged")
        mx = []
        with np.load(d/"projections.npz", allow_pickle=False) as z:
            n = len(a["ids"])
            require(z["x"].shape==(6,n,2048) and z["y"].shape==(6,n,512), "projection archive shape")
            xx, yy = z["x"], z["y"]
            for i, (x,y,rows) in enumerate(zip(xx, yy, a["rows"], strict=True)):
                bias = state[f"model.decoder.layers.{i}.fc2.bias"].numpy()
                require(np.array_equal(bias,z["bias"][i]), "bias")
                require([strongest(row) for row in x]==[j[0] for j in rows], "noncausal band selection")
                def weight(k):
                    name=f"{k}-{i}.npy"; p=root/"oracle"/name
                    require(sha256_file(p)==seal["oracle"][name], "independent dense levels")
                    return np.load(p,allow_pickle=False)
                bands = [8 if arm=="full" else -1 if arm=="missing" else row[1] for row in rows]
                truth = local_projection(x,weight("w4"),weight("w6"),bands,bias)
                require(np.allclose(y,truth,rtol=2e-5,atol=2e-4), f"{arm}/{i}: local FC2 mismatch")
                mx.append(float(np.max(abs(y-truth))))
        result[arm] = dict(per_layer_max_abs=mx, comparisons=n*6)
    return dict(study=study_pin, pins=replay_pins, cells=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    p.add_argument("study_pin");p.add_argument("replay_pins",nargs=4);a=p.parse_args()
    print(json.dumps(audit(a.root,a.study_pin,a.replay_pins),sort_keys=True,allow_nan=False))
