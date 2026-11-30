"""Fresh teacher-forced windows, selected before learning any channel order."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from freeze_anchor_allocation import historical_ranges, checked_git_blob, TOKENIZER_FILES, PLAY, TEST_SHA, TRAIN_SHA
from freeze_k_requests import FIRST, SECOND, THIRD, FOURTH, FIFTH, SIXTH
from harpq import k_requests
from harpq.anchor_allocation import stratified
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.qpredict import add_prior,PANEL_SEAL as PREDICT,PINS as PREDICT_IDS
from harpq.qgroup import SEAL as QGROUP
from harpq.qleaf import SEAL as LEAF,PINS as LEAF_IDS
from harpq.qlang import SEAL as LANG,PINS as LANG_IDS


def freeze(a):
    for name, digest in TOKENIZER_FILES.items():
        if len(digest) == 40:
            checked_git_blob(a.tok/name, digest)
        elif sha256_file(a.tok/name) != digest:
            raise ValueError("tokenizer changed")
    tok = AutoTokenizer.from_pretrained(a.tok, local_files_only=True, trust_remote_code=False)
    spans = dict(fit=[(i*2811494//512-64, i*2811494//512+65) for i in range(1,512)],
                 wiki=historical_ranges(a), play=[])
    seen = []
    priors = (FIRST, SECOND, THIRD, FOURTH, FIFTH, SIXTH)
    for root, pin in zip(a.prior, priors, strict=True):
        seal = json.loads(bound_bytes(root/"seal.json", pin, 1<<16))
        for key, rec in seal.get("panels", seal).items():
            path = root/(key+".npy")
            if sha256_file(path) != rec.get("file", rec.get("ids")):
                raise ValueError("prior changed")
            seen.append(np.load(path, allow_pickle=False))
            spans[key if key in ("wiki","play") else "fit"].extend((s,s+65) for s in rec["starts"])
    req = json.loads(bound_bytes(a.requests/"seal.json", k_requests.SEAL, 65536))
    if req["ids"] != k_requests.PANEL or sha256_file(a.requests/"ids.npy") != k_requests.PANEL:
        raise ValueError("request panel changed")
    seen.append(np.load(a.requests/"ids.npy", allow_pickle=False))
    for key, source in (("fit","train"), ("play","play")):
        spans[key].extend((s,s+65) for s in req["sources"][source]["starts"])
    previous=getattr(a,"after_qgroup",None)
    if previous is not None:add_prior(previous,spans,seen)
    predictor=getattr(a,"after_predictor",None)
    if predictor is not None:
        if previous is None:raise ValueError("missing original layout exclusion")
        add_prior(predictor,spans,seen,pin=PREDICT,pins=PREDICT_IDS)
    leaf=getattr(a,"after_leaf",None)
    if leaf is not None:
        if predictor is None:raise ValueError("missing page study exclusion")
        add_prior(leaf,spans,seen,pin=LEAF,pins=LEAF_IDS)
    lang=getattr(a,"after_lang",None)
    if lang is not None:
        if leaf is None:raise ValueError("missing language study exclusion")
        add_prior(lang,spans,seen,pin=LANG,pins={k:LANG_IDS[k] for k in spans})
    a.out.mkdir(mode=0o700)
    meta = {}
    for key,path,pin,count,seed in (("fit",a.train,TRAIN_SHA,32,620351),("wiki",a.test,TEST_SHA,64,620352),
                                    ("play",a.play,PLAY,64,620353)):
        if sha256_file(path) != pin:
            raise ValueError("corpus changed")
        text = (path.read_text(encoding="utf-8") if key=="play" else
                "\n\n".join(pq.read_table(path, columns=["text"])["text"].to_pylist()))
        ids = np.asarray(tok.encode(text,add_special_tokens=False,truncation=False),dtype="<i8")
        if previous is not None:seed+=10
        if predictor is not None:seed+=10
        if leaf is not None:seed+=10
        if lang is not None:seed+=10
        starts, rows = stratified(ids,count,spans[key],seen,seed)
        seen.append(rows)
        out = a.out/(key+".npy")
        np.save(out,rows,allow_pickle=False)
        meta[key] = dict(seed=seed, starts=starts, file=sha256_file(out), source=pin)
    with (a.out/"seal.json").open("x") as f:
        seal=dict(panels=meta, prior=priors, requests=k_requests.SEAL)
        if previous is not None:seal["excluded_qgroup"]=QGROUP
        if predictor is not None:seal["excluded_predictor"]=PREDICT
        if leaf is not None:seal["excluded_leaf"]=LEAF
        if lang is not None:seal["excluded_lang"]=LANG
        json.dump(seal,f,sort_keys=True)
    print(sha256_file(a.out/"seal.json"), flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("train","test","play","tok","w4","upper","mlp","e6","replica","requests","out"):
        p.add_argument(k,type=Path)
    p.add_argument("prior",nargs=6,type=Path)
    p.add_argument("--after-qgroup",type=Path,help="select disjoint predictor study with fixed seeds 620361–3")
    p.add_argument("--after-predictor",type=Path,help="select disjoint detached-page study, seeds 620371–3")
    p.add_argument("--after-leaf",type=Path,help="disjoint full-model language screen, seeds 620381–3")
    p.add_argument("--after-lang",type=Path,help="disjoint down/up budget test, seeds 620391–3")
    freeze(p.parse_args())
