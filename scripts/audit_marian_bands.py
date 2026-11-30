"""Verify sealed inputs, eight arm archives, per-token extents, logits and quality."""
import argparse
import json
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file
from harpq.marian_audit import audit_reads, sentence_nll

ARMS = ("cal","fp32","w4","oracle","dynamic","static","full","missing")
SEAL = "fbaaa087ce1c6817f4afc23c124fb2b003943ca0825ce5660654b10ea2d89450"
GPU = "GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"


def require(value, msg):
    if not value:
        raise ValueError(msg)


def read(path, pin):
    require(sha256_file(path)==pin, path.name)
    return json.loads(path.read_bytes())


def audit(root, pins):
    seal = read(root/"core/seal.json", SEAL)
    panel = read(root/"core/panel.json", seal["panel"])
    require(len(set(pins)) == len(ARMS), "eight independent pins required")
    traces, scores, preds, costs, logits = {}, {}, {}, {}, {}
    for arm, pin in zip(ARMS, pins, strict=True):
        d = root/(arm+"-run")
        res = read(d/"result.json", pin)
        require((res["arm"], res["seal"], res["gpu"])==(arm, SEAL, GPU), "identity")
        selected = panel["cal" if arm=="cal" else "test"]
        ids = [i for row in selected for i in row["tgt"]]
        ends = np.cumsum([len(r["tgt"]) for r in selected]).tolist()
        require((res["ids"], res["ends"])==(ids, ends), "targets")
        rows = res["rows"]
        if arm == "cal":
            fixed = [int(np.bincount([t[0] for t in layer], minlength=8).argmax()) for layer in rows]
            require(res["fixed"]==fixed, "static fit")
        if arm == "static":
            require(res["fixed"]==fixed, "calibration leak")
        path = d/"logits.npy"
        require(sha256_file(path)==res["logits"], "logit archive")
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        require(arr.dtype==np.float32 and arr.shape==(len(ids), 58101), "unexpected logits")
        sizes = audit_reads(arm, rows, len(ids), fixed)
        if arm == "cal":
            continue
        traces[arm] = [[v[1] for v in layer] for layer in rows]
        costs[arm] = [b//len(ids) for b in sizes]
        scores[arm] = sentence_nll(arr, ids, ends)
        preds[arm] = arr.argmax(1)
        logits[arm] = arr
    n = len(ids)
    a, b = logits["dynamic"], logits["oracle"]
    err = float(np.max(abs(a-b)))
    require(np.allclose(a,b,rtol=2e-5,atol=2e-3) and np.array_equal(preds["dynamic"],preds["oracle"])
            and traces["dynamic"]==traces["oracle"], "dense hybrid mismatch")
    require(np.array_equal(logits["missing"],logits["w4"]), "fallback changed W4 logits")
    weights = np.diff([0,*ends])
    cells = {k: dict(nll=float(np.average(values, weights=weights)), per_sentence=values,
                     same_top1_fp32=int((preds[k]==preds["fp32"]).sum()),
                     target_top1=int((preds[k]==ids).sum()), bytes=costs[k]) for k,values in scores.items()}
    d = cells["dynamic"]["nll"]
    wins = int((np.array(scores["dynamic"])<scores["static"]).sum())
    return dict(seal=SEAL, panel=seal["panel"], pins=pins, targets=n, fixed=fixed, cells=cells,
                dynamic_bands=[np.bincount(row,minlength=8).tolist() for row in traces["dynamic"]],
                dynamic_oracle_max_abs=err, dynamic_oracle_top1=n, fallback_bit_exact=True,
                dynamic_static_wins=wins, descriptive_gate=bool(d<min(cells[k]["nll"] for k in ("static","w4"))
                                                               and wins>len(ends)//2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("pins",nargs=8)
    a=p.parse_args();print(json.dumps(audit(a.root,a.pins),sort_keys=True,allow_nan=False))
