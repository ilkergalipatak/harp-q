"""Count *at most* eligible articles. No model, score arrays, draw, or reserved text."""
import argparse
from hashlib import sha1, sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from mistral_spec import TOKENIZER_FILES
from protected_documents import excluded_articles
from wiki_document_roster import heading_offsets


TRAIN = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"
ACT = "f235e3419fcbac1da8f0a4113c232875a8ab4ca9a9d5f5e304c5e7c1e3fa7ca5"
LAST = "9edcb2e4e0bd663e839cc819c7bba6de658046903a9302b2457c0ec4f4be7757"
END = "10929d17f246985f112072546abafec54a55ee5f40c5e53e19952fa110b43e53"
HISTORY = ("anchor-allocate.LRK8uR/panels", "anchor-causal.jtPIT7/panels",
           "anchor-causal.jtPIT7/confirmation/panels", "ktail.q0eNje/panels",
           "kfill.lJ4jcW/panels", "krank.kP7yli/panels", "qgroup.SN39rm/panels",
           "qpredict.Nw7uUv/panels", "qleaf.xD1fct/panels", "qlang.1JZevn/panels",
           "qswap.BHjozY/panels")


def checked(path, pin):
    raw = path.read_bytes()
    h = sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw) if len(pin) == 40 else sha256(raw)
    if h.hexdigest() != pin:
        raise ValueError(f"changed file: {path.name}")
    return raw


def audit(root):
    train = root / "anchor-allocate.LRK8uR/train.parquet"
    checked(train, TRAIN)
    folder = root / "input-recovery.Jcxe4w/tok"
    if {p.name for p in folder.iterdir()} != set(TOKENIZER_FILES):
        raise ValueError("unexpected tokenizer file set")
    for name, pin in TOKENIZER_FILES.items():
        checked(folder / name, pin)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    rows = pq.read_table(train, columns=["text"])["text"].to_pylist()
    chars = heading_offsets(rows)
    startchars = np.r_[0, np.cumsum([len(row) + 2 for row in rows[:-1]])]
    firstrows = [int(np.searchsorted(startchars, c)) for c in chars]
    text = "\n\n".join(rows)
    enc = tok(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
    ids, off = np.asarray(enc.input_ids), np.asarray(enc.offset_mapping)
    if (len(ids) != 2811494 or off.shape != (len(ids), 2) or np.any(np.diff(off, axis=0) < 0)
            or not np.array_equal(startchars[firstrows], chars)):
        raise ValueError("changed train corpus or offset geometry")
    cuts = [int(i) for i in np.searchsorted(off[:, 0], chars)]
    if (not np.array_equal(off[cuts, 0], chars)
            or any(i and off[i-1, 1] > c for i, c in zip(cuts, chars, strict=True))):
        raise ValueError("a source token crosses an article heading")
    cuts.append(len(ids))
    spans, seals = {}, {}

    def seal(name, pin):
        seals[name] = pin
        return json.loads(checked(root / name / "seal.json", pin))

    def record(name, filename, pin, starts):
        x = np.load(BytesIO(checked(root / name / filename, pin)), allow_pickle=False)
        want = np.stack([ids[s:s+x.shape[1]] for s in starts])
        if x.dtype != np.int64 or x.shape[1] != 65 or not np.array_equal(want, x):
            raise ValueError("source coordinates differ: " + name + "/" + filename)
        spans[name + "/" + filename] = [(s, s + 65) for s in starts]

    last = seal("qlayer.cxf0UF/micro-panels", LAST)
    for name, pin in zip(HISTORY, last["prior"], strict=True):
        obj = seal(name, pin)
        for k, d in obj.get("panels", obj).items():
            if k not in ("play", "wiki"):
                record(name, k+".npy", d.get("file", d.get("ids")), d["starts"])
    for name, pin in (("qlayer.cxf0UF/panels", last["after_first"]), ("qlayer.cxf0UF/micro-panels", LAST)):
        d = seal(name, pin)
        record(name, "dev.npy", d["panel"], d["starts"])
    tail = seal("mistral-refinement-regret-v1/panel-e", END)
    for name, pin in (("mistral-conditional-up-v1/panel", tail["after"]),
                      ("mistral-conditional-up-v1/replica/panel", tail["after_b"]),
                      ("mistral-split-purchase-v1/panel", tail["after_c"]),
                      ("mistral-split-purchase-v1/panel-d", tail["after_d"]),
                      ("mistral-refinement-regret-v1/panel-e", END)):
        d = seal(name, pin)
        if d["source"] != TRAIN:
            raise ValueError("wrong split")
        record(name, "targets.npy", d["targets"], d["starts"])
    # Prove the original G03/G09 fit *and* evaluation are in the excluded set.
    reg = root / "mistral-refinement-regret-v1"
    act = json.loads(checked(reg / "pair-stripe.QIsoyn/act/result.json", ACT))
    inputs = checked(reg / "block-fit-inputs.i64", act["inputs"])
    fit = np.load(root / "anchor-causal.jtPIT7/panels/fit.npy", allow_pickle=False)
    if fit.shape != (32, 65) or fit[:, :64].astype("<i8").tobytes() != inputs:
        raise ValueError("the 2048 earlier activation IDs are not traced to the excluded source")
    touched = excluded_articles(cuts, [r for group in spans.values() for r in group])
    free = [r for i, r in enumerate(firstrows) if i not in touched]
    return dict(train=TRAIN, tokenizer=TOKENIZER_FILES, raw_rows=len(rows), tokens=len(ids),
                articles=len(chars), heading_rows=firstrows, token_cuts=cuts, seals=seals,
                historical_spans=spans, old_act=ACT, old_input=act["inputs"],
                used=len(touched), remaining_upper=len(free), possible_rows=free,
                admitted=False, score_files_opened=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(json.dumps(audit(a.root), sort_keys=True, allow_nan=False))
