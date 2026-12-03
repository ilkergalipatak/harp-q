"""Recover early Mistral histories and the two training requests at their original IDs."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from audit_protected_train import TRAIN, checked
from protected_documents import excluded_articles

PINS = ["02f6f11509e7fe9855d9a772e2218862e9823e4f03ffa2ad1af6581ed52e94f0",
        "e096efaaeac2a09bcdc5e28c28aceff10fc8572af516fcd7005de9e6cab47d9b",
        "9681bdb9e7091b160c159d34de9e7bcc8394e9bbd9f3bb3ee3f367c14e4ae82d"]
KV = "863680cfd4b22429fb8715bc7e7a3fcbdb8bc19739e9af4bdf67a6ff79501065"
TEST = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"


def wire(x):
    buf = BytesIO()
    np.save(buf, x, allow_pickle=False)
    return sha256(buf.getvalue()).hexdigest()


def run(w, baseline_pin):
    base = json.loads(checked(w/"coverage.json", baseline_pin))
    old = [json.loads(checked(w/("early-"+name)/"protocol.json", pin))
           for name, pin in zip(("mixed", "inter", "signal"), PINS, strict=True)]
    root = w.parent
    fold = root/"input-recovery.Jcxe4w/tok"
    for name, pin in base["tokenizer"].items():
        checked(fold/name, pin)
    tok = AutoTokenizer.from_pretrained(fold, local_files_only=True, trust_remote_code=False)
    intervals, kva = [], {}
    for split, corpus, pin, phase in (
        ("train", "anchor-allocate.LRK8uR/train.parquet", TRAIN, "cal"),
        ("test", "input-recovery.Jcxe4w/test.parquet", TEST, "confirm"),
    ):
        src = root/corpus
        checked(src, pin)
        rows = pq.read_table(src, columns=["text"])["text"].to_pylist()
        ids = np.asarray(tok.encode("\n\n".join(rows), add_special_tokens=False, truncation=False), "<i8")
        first = old[0]["splits"][split]
        if len(ids) != first["corpus_tokens"]:
            raise ValueError("unexpected split token count")
        previous = []
        for v in [first] + [parts for proto in old[1:] for parts in proto["phases"].values() if parts["split"] == split]:
            starts = v["starts"]
            if v["data_sha256"] != pin or wire(np.stack([ids[s:s+129] for s in starts])) != v.get("sha256", v.get("ids_sha256")):
                raise ValueError("historical 129-ID row hash differs")
            previous.extend(starts)
            if split == "train":
                intervals.extend((s, s+129) for s in starts)
        starts = [(16*i+11)*len(ids)//512-32 for i in range(32)]
        kva[phase] = dict(split=split, data=pin, ids=wire(np.stack([ids[s:s+65] for s in starts])),
                          count=len(ids), starts=starts, excluded=previous)
        if split == "train":
            intervals.extend((s, s+65) for s in starts)
            q = "krequests.qsSTeu/panel"
            last = json.loads(checked(root/"qlayer.cxf0UF/micro-panels/seal.json",
                                      base["seals"]["qlayer.cxf0UF/micro-panels"]))
            req = json.loads(checked(root/q/"seal.json", last["requests"]))
            rr = np.load(BytesIO(checked(root/q/"ids.npy", req["ids"])), allow_pickle=False)
            ss = req["sources"]["train"]["starts"]
            if rr.shape != (4, 65) or req["sources"]["train"]["source"] != TRAIN or not np.array_equal(rr[:2], np.stack([ids[s:s+65] for s in ss])):
                raise ValueError("historical two training requests differ")
            intervals.extend((s, s+65) for s in ss)
    kv = dict(receipt=old[0]["receipt_sha256"], prior=PINS, phases=kva)
    if sha256(json.dumps(kv, sort_keys=True).encode()).hexdigest() != KV:
        raise ValueError("reconstructed complete early KV protocol hash differs")
    touched = excluded_articles(base["token_cuts"], intervals)
    return dict(source=TRAIN, old_protocols=PINS, kv=KV, coverage=baseline_pin,
                train_spans=intervals, article_rows=sorted(base["heading_rows"][i] for i in touched),
                prior_test_reconstruction_only=True, score_files_opened=0)


if __name__ == "__main__":
    print(json.dumps(run(Path.cwd(), sys.argv[1]), sort_keys=True))
