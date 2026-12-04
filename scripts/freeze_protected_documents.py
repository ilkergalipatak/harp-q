"""Collision-only preflight or final blind draw. Never open task labels or the WMT reserve."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from audit_protected_train import TRAIN, checked
from protected_documents import ranked_articles, window_hits

AUDITS = {
    "coverage": "47e21cb5a58877c95a38e235f9da9fadc5187f7a92627bac8e6ad2edb38bbc85",
    "legacy": "c219a083051de3e6c3a7a02e580e48c22df15f5ffc917cdd97d3655f9c74aaf3",
    "granite": "03a31674cf2b0a22d1ee32a61509544b499572a6de87db824740e4df4d9d31df",
    "early": "90b49b417b143e7db2a5d129021fe0045de2b3da0383db7ac00109aefca95110",
}
TEST = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
VALID = "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
PLAY = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
SCREEN = "8901b156b86bee78b387858e6bc7e8cdade28912d533eee2d4cc7a2e3ecabb0a"
SCREEN_DIR = ("qlayer.cxf0UF/down-cell-dev-v1/static-mc1-v1/external-v1/physical-v1/"
              "quarters-v1/deployment32-v1/gate-scale-v1/document-reserve-v1")


def run(w, validation, out, previous_panel=None, rule_pin=None, second_panel=None):
    w = w.resolve(strict=True)
    if (validation is None) != (out is None):
        raise ValueError("final mode requires the old validation file and a fresh output directory")
    if (previous_panel is None) != (rule_pin is None) or (previous_panel is not None and out is None):
        raise ValueError("follow-up requires previous seal, frozen rule and a fresh destination")
    if second_panel is not None and previous_panel is None:
        raise ValueError("third cohort requires both earlier seals")
    if out is not None:
        if out.exists():
            raise FileExistsError(out)
        checked(validation, VALID)
    root = w.parent
    logs = {k: json.loads(checked(w/(k+".json"), p)) for k, p in AUDITS.items()}
    base = logs["coverage"]
    if logs["early"]["coverage"] != AUDITS["coverage"] or base["train"] != TRAIN:
        raise ValueError("different provenance run")
    eligible = set(base["possible_rows"]).difference(*(logs[k]["article_rows"] for k in ("legacy","granite","early")))
    directory = root/"input-recovery.Jcxe4w/tok"
    for k, pin in base["tokenizer"].items():
        checked(directory/k, pin)
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    def enc(text):
        return np.asarray(tok.encode(text, add_special_tokens=False, truncation=False), dtype="<i8")
    def wiki(p, pin):
        checked(p, pin)
        return pq.read_table(p, columns=["text"])["text"].to_pylist()
    rows = wiki(root/"anchor-allocate.LRK8uR/train.parquet", TRAIN)
    full = enc("\n\n".join(rows))
    if len(full) != base["tokens"]:
        raise ValueError("source tokenizer drift")
    # Compare both standalone article tokenization and the original joined-corpus view.
    heads, cuts = base["heading_rows"], base["token_cuts"]
    by_row, ordinals = {}, {r: i for i, r in enumerate(heads)}
    for i, start in enumerate(heads):
        stop = heads[i+1] if i+1 < len(heads) else len(rows)
        prefix = enc("\n\n".join(rows[start:stop]))[:64]
        if len(prefix) == 64:
            by_row[start] = prefix
    pins = {r: sha256(ids.tobytes()).hexdigest() for r, ids in by_row.items()}
    candidates = {r: pins[r] for r in eligible if r in pins}
    if previous_panel is None:
        chosen = ranked_articles(TRAIN, candidates)
    else:
        from protected_documents import following_articles
        import re
        if not re.fullmatch("[0-9a-f]{64}", rule_pin):
            raise ValueError("invalid frozen rule identity")
        previous_pin = "c18190a05f9817fb5f8f0214183fca9a314f212ed141fcb648befc785addcc4b"
        old = json.loads(checked(previous_panel/"seal.json", previous_pin))
        chosen = following_articles(TRAIN, candidates, old["rows"], old["prefix_sha256"])
        if second_panel is not None:
            from hybrid_language import next_panel
            second_pin = "08f28c52e136c35b1d2d37de0644694de2e606792e36485dedc85a34d742c0c6"
            second = json.loads(checked(second_panel/"seal.json", second_pin))
            if second["previous_panel"] != previous_pin or second["rows"] != chosen:
                raise ValueError("second cohort is not the registered follow-up")
            chosen = next_panel(TRAIN, candidates, [(v["rows"], v["prefix_sha256"]) for v in (old, second)])
    streams = {"wiki_test": enc("\n\n".join(wiki(root/"input-recovery.Jcxe4w/test.parquet", TEST))),
               "play": enc(checked(root/"anchor-allocate.LRK8uR/shakespeare.txt", PLAY).decode("utf-8"))}
    if validation is not None:
        streams["wiki_validation"] = enc("\n\n".join(wiki(validation, VALID)))
    expected = {"wiki_test": 334660, "play": 361972, "wiki_validation": 292994}
    if any(len(x) != expected[k] for k, x in streams.items()):
        raise ValueError("wrong comparison-only source")
    # Already-used English screen only. No translations, scores or unopened reserve.
    screen = [np.asarray(rec[3], dtype="<i8") for rec in json.loads(checked(root/SCREEN_DIR/"screen.json", SCREEN))]
    if len(screen) != 64 or any(x.shape != (65,) for x in screen):
        raise ValueError("historical screen ID shape differs")
    for r in chosen:
        i = ordinals[r]
        if cuts[i+1]-cuts[i] < 64:
            raise ValueError("ambiguous short article in joined view; no redraw")
        for seq in (by_row[r], full[cuts[i]:cuts[i]+64]):
            if any(s < cuts[i] or s+64 > cuts[i+1] for s in window_hits(full, seq)):
                raise ValueError("duplicate in another training article; no redraw")
            if any(window_hits(x, seq) for x in [*streams.values(), *screen]):
                raise ValueError("duplicate historical source; no redraw")
            if any(k != r and np.array_equal(seq, prefix) for k, prefix in by_row.items()):
                raise ValueError("duplicate standalone article start; no redraw")
    result = dict(train=TRAIN, tokenizer=base["tokenizer"], provenance=AUDITS,
                  eligible_before_length=len(eligible), eligible_after_length=len(eligible.intersection(by_row)),
                  comparison_inputs=dict(wiki_test=TEST, play=PLAY, historical_screen=SCREEN),
                  collisions=0, scored=False, admitted=False)
    if out is None:
        result["missing_check"] = "old-wiki-validation"
        return result  # Deliberately expose neither drawn IDs nor their digests.
    ids = np.stack([by_row[r] for r in chosen])
    if ids.shape != (16, 64):
        raise ValueError("incomplete panel")
    out.mkdir(mode=0o700)
    with (out/"ids.npy").open("xb") as f:
        np.save(f, ids, allow_pickle=False)
    result["comparison_inputs"]["wiki_validation"] = VALID
    if previous_panel is not None:
        result.update(previous_panel=previous_pin, rule_sha256=rule_pin,
                      available_after_previous=len(candidates)-len(old["rows"]))
        if second_panel is not None:
            result["second_panel"] = second_pin
            result["available_after_previous"] -= len(second["rows"])
    result.update(admitted=True, rows=chosen, doc_ends=[heads[i+1] if i+1<len(heads) else len(rows)
                  for i in map(ordinals.get, chosen)], prefix_sha256=[pins[r] for r in chosen],
                  ids_sha256=sha256((out/"ids.npy").read_bytes()).hexdigest())
    with (out/"seal.json").open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False)
    return {"admitted": True, "windows": 16, "positions": 1024, "seal": sha256((out/"seal.json").read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--previous-panel", type=Path)
    parser.add_argument("--second-panel", type=Path)
    parser.add_argument("--rule-pin")
    args = parser.parse_args()
    print(json.dumps(run(args.work, args.validation, args.out, args.previous_panel, args.rule_pin, args.second_panel),
                     sort_keys=True, allow_nan=False))
