"""Locate TinyLlama's historical fit/probe in raw articles, without its checkpoint."""
from bisect import bisect_right
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
import pyarrow.parquet as pq
from audit_protected_train import TRAIN, checked
from wiki_document_roster import heading_offsets


def audit(work):
    root = work.parent
    p = root / "anchor-allocate.LRK8uR/train.parquet"
    checked(p, TRAIN)
    bp = "1830ca4afa473049cb0701eb9256f5f80db973d7999c4c3a153721d902444ea2"
    cp = "f47bbc4af8127f826e812f209676297cfc83a524918574054cb65d69607f6c27"
    b = json.loads(checked(work / "legacy-b1/protocol.json", bp))
    c = json.loads(checked(work / "legacy-c2/protocol.json", cp))
    vocab = root / "anchor-allocate.LRK8uR/llama/models/ggml-vocab-llama-spm.gguf"
    vp = "16c3724582d59aa8bf84711894e833f916ee46a31d80e21312759c48bf8d0e69"
    checked(vocab, vp)
    if b["split_sha256"]["train"] != TRAIN or c["calibration_blocks"] != b["selection"]["calibration_blocks"]:
        raise ValueError("different archived source or block plan")
    rows = pq.read_table(p, columns=["text"])["text"].to_pylist()
    text = "\n\n".join(rows)
    heading = set(heading_offsets(rows))
    chars = [0]
    bytepos = [0]
    for r in rows:
        chars.append(chars[-1]+len(r)+2)
        bytepos.append(bytepos[-1]+len(r.encode("utf-8"))+2)
    heads = [i for i in range(len(rows)) if chars[i] in heading]
    raw = subprocess.run([work / "vocab-offsets", vocab], input=text.encode("utf-8"),
                         stdout=subprocess.PIPE, check=True).stdout
    wire = np.frombuffer(raw, "<i4").reshape(-1, 2)
    if len(wire) != b["split_token_counts"]["train"] or len(wire) != c["train_token_count"]:
        raise ValueError(f"legacy training token count differs: {len(wire)}")
    ids, offsets = wire.T
    if (offsets[0] != 0 or np.any(np.diff(offsets) < 0)
            or np.any(offsets >= len(text.encode("utf-8")))):
        raise ValueError("invalid byte offsets")
    touched, pins = set(), {}
    starts = [bytepos[i] for i in heads]
    def include(blocks):
        for n in blocks:
            a, z = n*512, (n+1)*512
            lo = bisect_right(starts, int(offsets[a])) - 1
            hi = bisect_right(starts, int(offsets[z])-1) - 1
            touched.update(heads[i] for i in range(max(0, lo), hi+1))
    for name, blocks in dict(**b["selection"]["calibration_blocks"], probe=c["probe_blocks"]).items():
        ix = np.array(blocks)[:, None]*512 + np.arange(512)
        pin = sha256(ids[ix].astype("<i8").tobytes()).hexdigest()
        want = c["probe_token_sha256"] if name == "probe" else b["selection"]["token_sha256"]["calibration_"+name]
        if pin != want:
            raise ValueError("token IDs differ from archived observations: " + name)
        include(blocks)
        pins[name] = pin
    include(range(4))  # first four source blocks were reserved for the initial calibration.
    return dict(train=TRAIN, vocab=vp, b1=bp, c2=cp, windows=pins, tokens=len(ids),
                article_rows=sorted(touched), first_four_conservative=True, scores_opened=0)


if __name__ == "__main__":
    print(json.dumps(audit(Path.cwd()), sort_keys=True, allow_nan=False))
