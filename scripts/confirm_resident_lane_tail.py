"""Run a single isolated fold or verify all three policies and native raw logits."""
import argparse
from contextlib import chdir
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from audit_ffn_floor import scope
from audit_recoverable_confirmation import check_native_logits, window_losses
from harpq.lane_residency import CONFIRM_PANEL, confirm, verify_residency
from learned_gate_external import TOOL, run as native
from run_static_three import score as score_static
from score_resident_lane_tail import digest, env, g, gpu_lock, run as score_resident

ARMS = ("resident", "q4", "static")
STATIC = "7fe2985a704f324d1a878b5d8a832f42cf72b406cca11f4bdfc60c3db7a79670"


def inputs(root, j):
    panel = root/"panel.json"
    assert digest(panel) == CONFIRM_PANEL and j in range(4)
    f = root/f"inputs{j}.i64"
    pin = json.loads(panel.read_bytes())["inputs"][j]
    assert digest(f) == pin and f.stat().st_size == 32768
    return f, pin


def reference(arm):
    if arm == "static":
        f = env("S")/"quality/result.json"
        assert digest(f) == STATIC
    else:
        f = Path("quality/result.json")
        assert digest(f) == json.loads(Path("resident.json").read_bytes())["quality"]
    return json.loads(f.read_bytes())


def score(root, j, arm):
    f, pin = inputs(root, j)
    out = root/f"{arm}{j}"
    if arm == "q4":
        tool = env("GGROOT")/"mistral-external-history-v1/toolchain.sha256"
        assert digest(tool) == TOOL
        out.mkdir(mode=0o700)
        with gpu_lock(g.GPU):
            native(SimpleNamespace(gguf=env("G"), exe=Path(tool.read_text().splitlines()[0].split()[1]),
                                   tool=tool, inputs=f, out=out), input_pin=pin)
        return
    expected = reference(arm)
    with patch.object(g, "CAL_INPUT", pin):
        if arm == "static":
            out.mkdir(mode=0o700)
            with chdir(out):
                score_static(f, env("G"), env("L"), env("C"), env("S"))
        else:
            score_resident(out, f)
    assert json.loads((out/"result.json").read_bytes())["tensors"] == expected["tensors"]


def audit(root):
    rows, scopes, pins, worst = {a: [] for a in ARMS}, set(), {}, 0.
    templates = {a: reference(a) for a in ("resident", "static")}
    for j in range(4):
        f, pin = inputs(root, j)
        ids = np.fromfile(f, "<i8").reshape(64, 64)
        for arm in ARMS:
            p = root/f"{arm}{j}"
            doc = json.loads((p/"result.json").read_bytes())
            scope(doc)
            scopes.add(doc["scope"])
            pins[p.name] = digest(p/"result.json")
            assert doc["inputs"] == pin and doc["gguf"] == g.GG
            v = window_losses(p/("q4.npz" if arm == "q4" else "graph.npz"), doc["output"])
            rows[arm].append(v)
            if arm == "q4":
                assert doc["tool"] == TOOL
                worst = max(worst, check_native_logits(p, ids, doc, v))
            else:
                assert doc["tensors"] == templates[arm]["tensors"] and doc["lib"] == templates[arm]["lib"]
            if arm == "resident":
                rec = json.loads((p/"reads.json").read_bytes())
                assert rec["scope"] == doc["scope"]
                verify_residency(rec["cold"], rec["warm"], rec["cache"])
                pins[p.name+"/reads"] = digest(p/"reads.json")
    assert len(scopes) == 12
    return dict(**confirm(rows), raw_loss_worst=worst, panel=CONFIRM_PANEL, receipts=pins)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("audit", *ARMS))
    p.add_argument("fold", type=int, nargs="?", choices=range(4))
    args = p.parse_args()
    root = Path("confirm").resolve()
    if args.mode == "audit":
        print(json.dumps(audit(root), sort_keys=True))
    elif args.fold is None:
        p.error("a numbered fold is required")
    else:
        score(root, args.fold, args.mode)
