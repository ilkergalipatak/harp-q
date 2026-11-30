"""Four new natural-text requests, selected without any model scores."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from audit_k_rank import FIRST, SECOND, THIRD, FOURTH, FIFTH, SEAL as SIXTH
from freeze_anchor_allocation import PLAY, TRAIN_SHA, TOKENIZER_FILES, checked_git_blob
from harpq.anchor_allocation import stratified
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes


def freeze(a):
    for name, digest in TOKENIZER_FILES.items():
        if len(digest) == 40:
            checked_git_blob(a.tok/name, digest)
        elif sha256_file(a.tok/name) != digest:
            raise ValueError("different tokenizer")
    if sha256_file(a.train) != TRAIN_SHA or sha256_file(a.play) != PLAY:
        raise ValueError("different corpus")
    tok = AutoTokenizer.from_pretrained(a.tok, local_files_only=True, trust_remote_code=False)
    spans = {"train": [(i*2811494//512-64, i*2811494//512+65) for i in range(1, 512)], "play": []}
    priors = (FIRST, SECOND, THIRD, FOURTH, FIFTH, SIXTH)
    seen = []
    for folder, digest in zip(a.prior, priors, strict=True):
        meta = json.loads(bound_bytes(folder/"seal.json", digest, 65536))
        for key, rec in meta.get("panels", meta).items():
            path = folder/(key+".npy")
            if sha256_file(path) != rec.get("file", rec.get("ids")):
                raise ValueError("different prior windows")
            seen.append(np.load(path, allow_pickle=False))
            if key != "wiki":
                spans["play" if key == "play" else "train"].extend((s, s+65) for s in rec["starts"])
    texts = ["\n\n".join(pq.read_table(a.train, columns=["text"])["text"].to_pylist()),
             a.play.read_text(encoding="utf-8")]
    selected, sources = [], {}
    for key, seed, text, digest in zip(("train","play"), (620341,620342), texts, (TRAIN_SHA,PLAY), strict=True):
        ids = np.array(tok.encode(text, add_special_tokens=False, truncation=False), dtype="<i8")
        starts, rows = stratified(ids, 2, spans[key], seen, seed)
        selected.append(rows)
        seen.append(rows)
        sources[key] = dict(source=digest, starts=starts, seed=seed)
    a.out.mkdir(mode=0o700)
    path = a.out/"ids.npy"
    np.save(path, np.concatenate(selected), allow_pickle=False)
    with (a.out/"seal.json").open("x") as f:
        json.dump(dict(sources=sources, prior=priors, ids=sha256_file(path)), f, sort_keys=True)
    print(sha256_file(a.out/"seal.json"), sha256_file(path), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("tok","train","play","out"):
        p.add_argument(n, type=Path)
    p.add_argument("prior", nargs=6, type=Path)
    freeze(p.parse_args())
