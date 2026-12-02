"""Reproduce the fixed-stride panel using only the pinned WSL training source.

Run in a fresh output directory with STUDY_ROOT and PRIOR_LAYER_VALUE as
arguments. Replays E to establish the exclusions; E is never scored here.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import freeze_conditional_up as history
from harpq.integrity import sha256_file
from harpq.lane_residency import CONFIRM_PANEL
from harpq.recoverable_ladder import PANEL as NEXT_PANEL

PANEL = "d005d4ac48d7cc8ea37cd10db4766f16fae2b1f58c3e9c2eebf4115d1b5d7f28"
W4 = "620ce6ca811c5e10b82d919f9fa9d2f40f765868f89e58fe69b6f070230e0fc1"
LAYER = "de8b8d2d0fd1a8508bdb96a4243748f9d399beb0b7aa844e0df90acf8a1ef904"


def freeze(root, layer, out, *, after=None, after_ladder=None):
    if after_ladder is not None and after is None:
        raise ValueError("must replay both earlier confirmations")
    a = root / "mistral-conditional-up-v1"
    c = root / "mistral-split-purchase-v1"
    w4 = root / "mistral-w4-activation-v1/panel"
    e = root / "mistral-refinement-regret-v1/panel-e"
    out.mkdir(mode=0o700)
    sample = history.stratified

    def extra_panel(ids, n, spans, prior, seed):
        first, x = sample(ids, n, spans, prior, seed)
        es = json.loads((e / "seal.json").read_bytes())
        if (es["starts"] != first or sha256_file(e / "targets.npy") != es["targets"]
                or not np.array_equal(x, np.load(e / "targets.npy", allow_pickle=False))):
            raise ValueError("panel E did not reproduce")
        if sha256_file(w4 / "seal.json") != W4 or sha256_file(layer / "panel.json") != LAYER:
            raise ValueError("historical manifest mismatch")
        w = json.loads((w4 / "seal.json").read_bytes())["panels"]
        l = json.loads((layer / "panel.json").read_bytes())
        starts = list(first)
        prior_inputs = [(w4 / (k + ".npy"), w[k]["ids"], w[k]["starts"]) for k in ("fit", "gate")]
        prior_inputs.append((layer / "windows.npy", l["targets"], l["starts"]))
        for path, pin, offsets in prior_inputs:
            if (sha256_file(path) != pin or not np.array_equal(np.load(path, allow_pickle=False),
                    np.stack([ids[j:j + 65] for j in offsets]))):
                raise ValueError(f"historical windows do not reproduce: {path.name}")
            starts.extend(offsets)
        blocked = list(spans) + [(j, j + 65) for j in starts]
        offsets, windows = sample(ids, 256, blocked, [], 620733)
        def parts(w):
            return {f"inputs{j}.i64": w[j::4, :64].astype("<i8").tobytes() for j in range(4)}

        raw = parts(windows)
        files = {k:sha256(v).hexdigest() for k,v in raw.items()}
        record = dict(seed=620733, count=256, source=es["source"], excluded=len(blocked),
                      starts=offsets, partition="row modulo four", inputs=files,
                      E=sha256_file(e / "seal.json"), W=W4, L=LAYER)
        if after is not None:
            if (sha256_file(after / "panel.json") != PANEL or
                    json.loads((after / "panel.json").read_bytes()) != record or
                    any((after / k).read_bytes() != value for k,value in raw.items())):
                raise ValueError("prior 256-window panel did not reproduce")
            blocked += [(j,j+65) for j in offsets]
            offsets, windows = sample(ids, 256, blocked, [], 620736)
            raw = parts(windows)
            record = dict(seed=620736, prior=PANEL, source=es["source"], starts=offsets,
                          inputs={k:sha256(v).hexdigest() for k,v in raw.items()}, excluded=len(blocked))
        if after_ladder is not None:
            if (sha256_file(after_ladder / "panel.json") != NEXT_PANEL or
                    json.loads((after_ladder / "panel.json").read_bytes()) != record or
                    any((after_ladder / k).read_bytes() != v for k, v in raw.items())):
                raise ValueError("ladder panel did not reproduce")
            blocked += [(j, j+65) for j in offsets]
            offsets, windows = sample(ids, 256, blocked, [], 620739)
            sorted_offsets = sorted(offsets)
            if (len(offsets) != 256 or any(y-x < 65 for x, y in zip(sorted_offsets, sorted_offsets[1:]))
                    or any(v < hi and v+65 > lo for v in offsets for lo, hi in blocked)):
                raise ValueError("overlapping resident confirmation")
            raw = parts(windows)
            record = dict(seed=620739, source=es["source"], starts=offsets, excluded=len(blocked),
                          inputs=[sha256(v).hexdigest() for v in raw.values()])
        for k, value in raw.items():
            with (out / k).open("xb") as f:
                f.write(value)
        with (out / "panel.json").open("x") as f:
            json.dump(record, f, sort_keys=True)
        return first, x

    with patch.object(history, "stratified", extra_panel):
        history.freeze(root, out / "e-replay", a / "panel", a / "replica/panel", c / "panel", c / "panel-d")
    pin = CONFIRM_PANEL if after_ladder is not None else NEXT_PANEL if after is not None else PANEL
    if (sha256_file(out / "e-replay/seal.json") != sha256_file(e / "seal.json")
            or sha256_file(out / "panel.json") != pin):
        raise ValueError("final panel seal mismatch")
    return pin


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study_root", type=Path)
    p.add_argument("layer_value", type=Path)
    p.add_argument("--out", type=Path, default=Path("confirmation"))
    p.add_argument("--after", type=Path, help="verified 620733 panel to exclude for the 620736 ladder replication")
    p.add_argument("--after-ladder", type=Path, help="also exclude the verified 620736 panel for 620739")
    args = p.parse_args()
    print(freeze(args.study_root, args.layer_value, args.out, after=args.after, after_ladder=args.after_ladder))
