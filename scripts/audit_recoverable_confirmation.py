"""Recompute the sealed WSL fixed-stride decision in place without exporting logits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_ffn_floor import scope
from harpq.integrity import sha256_file
from harpq.qconfirm import check_placement
from harpq.recoverable_pairs import confirm, purchase, receipt
from learned_gate_external import GGUF, TOOL

PANEL = "d005d4ac48d7cc8ea37cd10db4766f16fae2b1f58c3e9c2eebf4115d1b5d7f28"
PLAN = "d000aa0ddf616380a1e45544712b58dab3533e3cfb12354354ab7630036f0d62"
RESULT = "a3077c85a3c0f1e67650475140b688fab0623115d6b1c5a84e3a3feb9c477754"


def read(path):
    return json.loads(path.read_bytes())


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def window_losses(path, pin):
    require(sha256_file(path) == pin, "wrong compact score archive")
    with np.load(path, allow_pickle=False) as z:
        require(z["lz"].shape == (64, 64) and z["known"].shape == (64, 63), "wrong scores")
        loss = z["lz"][:, 16:63] - z["known"][:, 16:63]
    require(np.isfinite(loss).all() and loss.min() >= 0, "invalid observed score")
    return loss.mean(1)


def check_native_logits(directory, ids, receipt, reference):
    """Rebuild all 64 per-history losses from the native vocabulary logits."""
    worst = 0.
    for k, triple in zip((0, 32), receipt["parts"], strict=True):
        raw, log = directory / f"part{k}.f32", directory / f"part{k}.stderr"
        wire = " ".join(map(str, ids[k:k+32].ravel())).encode("ascii")
        require([sha256(wire).hexdigest(),sha256_file(raw),sha256_file(log)] == triple
                and raw.stat().st_size == 262144000, "wrong native wire or logits")
        check_placement({},33,log.read_text())
        logits = np.memmap(raw,"<f4","r",shape=(32,64,32000))
        for i,v in enumerate(logits):
            x = v[16:63].astype("f8")
            mx = x.max(1)
            y = mx + np.log(np.exp(x-mx[:,None]).sum(1)) - x[np.arange(47),ids[k+i,17:64]]
            err = abs(y.mean()-reference[k+i])
            require(np.isfinite(err) and err < 1e-12, "native raw loss mismatch")
            worst = max(worst,err)
    return worst


def audit(study):
    root = study / "confirmation"
    panel, result = root / "panel.json", root / "result.json"
    require((sha256_file(panel), sha256_file(result)) == (PANEL, RESULT), "wrong sealed study")
    expected = read(result)
    mask = purchase(np.zeros((32, 112)))["stride"]
    bits = study / "fit/stride.bits"
    require(sha256_file(bits) == PLAN and
            np.packbits(mask, bitorder="little").tobytes() == bits.read_bytes(), "stride changed")
    candidate, reference, scopes, pins = [], [], set(), {}
    worst = 0.
    for j in range(4):
        inputs = root / f"inputs{j}.i64"
        s, q = root / f"stride{j}", root / f"q4{j}"
        for path in (s / "reads.json", s / "score.json", q / "result.json"):
            pins[path.relative_to(root).as_posix()] = sha256_file(path)
        sr, qr, demand = read(s / "score.json"), read(q / "result.json"), read(s / "reads.json")
        for r in (sr, qr):
            scope(r)
            scopes.add(r["scope"])
        require((qr["gguf"], qr["tool"]) == (GGUF, TOOL) and
                qr["inputs"] == read(panel)["inputs"][inputs.name] == sha256_file(inputs),
                "different external control or histories")
        ids = np.fromfile(inputs, "<i8").reshape(64, 64)
        require(sr["slots"] == 1904 and demand["arm"] == "stride" and demand["child_mounted"] is True,
                "wrong request")
        require(receipt(mask, demand["rows"]) == (1174405120, 499122176), "wrong bytes")
        candidate.append(window_losses(s / "scores.npz", sr["scores"]))
        ref = window_losses(q / "q4.npz", qr["output"])
        reference.append(ref)
        worst = max(worst,check_native_logits(q,ids,qr,ref))
    require(len(scopes) == 8 and pins == expected["receipts"], "reused scope or stale receipt")
    actual = confirm(candidate, reference)
    require(actual["pass"] == expected["gate"] and worst == expected["max_q4_raw_loss_difference"],
            "decision or raw parity changed")
    for key, field in (("point_pct", "point_pct"), ("upper_pct", "upper_pct"), ("halves", "halves"),
                       ("ppl", "stride_ppl"), ("reference_ppl", "q4_ppl")):
        require(np.allclose(actual[key], expected[field], atol=1e-10, rtol=0), "reported metric changed")
    return actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    print(json.dumps(audit(parser.parse_args().study), sort_keys=True))
