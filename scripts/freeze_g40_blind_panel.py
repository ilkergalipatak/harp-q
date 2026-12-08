"""Draw and seal the 5th strictly disjoint blind Mistral panel (14 remaining untouched documents) for G40.

Verifies and excludes G30 (16), G32 (16), G33 (16), and G37 (32) plus all historical
train/test/validation/Shakespeare/screen sources before admitting all 14 remaining untouched
WikiText articles (882 targets). Zero redraws, zero leakage.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from audit_protected_train import TRAIN, checked
from freeze_protected_documents import AUDITS, PLAY, SCREEN, SCREEN_DIR, TEST, VALID
from harpq.protected_documents import ranked_articles, window_hits

G30_PIN = "c18190a05f9817fb5f8f0214183fca9a314f212ed141fcb648befc785addcc4b"
G32_PIN = "08f28c52e136c35b1d2d37de0644694de2e606792e36485dedc85a34d742c0c6"
G33_PIN = "d933625d28488d414bf5aa21ab198c6e233953d4eb8fecf20ffd2cae59a4842c"
G37_PIN = "62f043d5b7384b9381c8819ebb1b51219ee080b62f8bd780ad68899b6d2be97b"


def draw_remaining(source_pin, candidates, prior_seals_with_counts, count):
    remaining = dict(candidates)
    used_hashes = set()
    for seal, expected_n in prior_seals_with_counts:
        rows = seal["rows"]
        hashes = seal["prefix_sha256"]
        if (
            len(rows) != expected_n
            or ranked_articles(source_pin, remaining, expected_n) != rows
            or [remaining[r] for r in rows] != hashes
            or used_hashes.intersection(hashes)
        ):
            raise ValueError("prior panel seal failed exact replay")
        used_hashes.update(hashes)
        for r in rows:
            del remaining[r]
    chosen = ranked_articles(source_pin, remaining, count)
    if len(chosen) != count or used_hashes.intersection(remaining[r] for r in chosen):
        raise ValueError("blind panel collided or had insufficient articles; no redraw")
    return chosen, len(remaining)


def run(work, validation, out, g30_panel, g32_panel, g33_panel, g37_panel, count=14):
    work = work.resolve(strict=True)
    if out.exists():
        raise FileExistsError(out)
    checked(validation, VALID)

    root = work.parent
    logs = {k: json.loads(checked(work / (k + ".json"), p)) for k, p in AUDITS.items()}
    base = logs["coverage"]
    if logs["early"]["coverage"] != AUDITS["coverage"] or base["train"] != TRAIN:
        raise ValueError("provenance mismatch")
    eligible = set(base["possible_rows"]).difference(*(logs[k]["article_rows"] for k in ("legacy", "granite", "early")))

    tok_dir = root / "input-recovery.Jcxe4w/tok"
    for k, pin in base["tokenizer"].items():
        checked(tok_dir / k, pin)
    tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True, trust_remote_code=False)

    def enc(text):
        return np.asarray(tok.encode(text, add_special_tokens=False, truncation=False), dtype="<i8")

    def wiki(p, pin):
        checked(p, pin)
        return pq.read_table(p, columns=["text"])["text"].to_pylist()

    rows = wiki(root / "anchor-allocate.LRK8uR/train.parquet", TRAIN)
    full = enc("\n\n".join(rows))
    if len(full) != base["tokens"]:
        raise ValueError("source tokenizer drift")

    heads, cuts = base["heading_rows"], base["token_cuts"]
    by_row, ordinals = {}, {r: i for i, r in enumerate(heads)}
    for i, start in enumerate(heads):
        stop = heads[i + 1] if i + 1 < len(heads) else len(rows)
        prefix = enc("\n\n".join(rows[start:stop]))[:64]
        if len(prefix) == 64:
            by_row[start] = prefix
    pins = {r: sha256(ids.tobytes()).hexdigest() for r, ids in by_row.items()}
    candidates = {r: pins[r] for r in eligible if r in pins}

    s30 = json.loads(checked(g30_panel / "seal.json", G30_PIN))
    s32 = json.loads(checked(g32_panel / "seal.json", G32_PIN))
    s33 = json.loads(checked(g33_panel / "seal.json", G33_PIN))
    s37 = json.loads(checked(g37_panel / "seal.json", G37_PIN))
    chosen, available_after = draw_remaining(
        TRAIN, candidates, [(s30, 16), (s32, 16), (s33, 16), (s37, 32)], count
    )
    assert available_after == 14 and len(chosen) == count

    streams = {
        "wiki_test": enc("\n\n".join(wiki(root / "input-recovery.Jcxe4w/test.parquet", TEST))),
        "play": enc(checked(root / "anchor-allocate.LRK8uR/shakespeare.txt", PLAY).decode("utf-8")),
        "wiki_validation": enc("\n\n".join(wiki(validation, VALID))),
    }
    expected = {"wiki_test": 334660, "play": 361972, "wiki_validation": 292994}
    if any(len(x) != expected[k] for k, x in streams.items()):
        raise ValueError("comparison source length mismatch")
    screen = [np.asarray(rec[3], dtype="<i8") for rec in json.loads(checked(root / SCREEN_DIR / "screen.json", SCREEN))]
    if len(screen) != 64 or any(x.shape != (65,) for x in screen):
        raise ValueError("historical screen ID shape mismatch")

    for r in chosen:
        i = ordinals[r]
        if cuts[i + 1] - cuts[i] < 64:
            raise ValueError("ambiguous short article; no redraw")
        for seq in (by_row[r], full[cuts[i] : cuts[i] + 64]):
            if any(s < cuts[i] or s + 64 > cuts[i + 1] for s in window_hits(full, seq)):
                raise ValueError("duplicate in another training article; no redraw")
            if any(window_hits(x, seq) for x in [*streams.values(), *screen]):
                raise ValueError("duplicate historical source; no redraw")
            if any(k != r and np.array_equal(seq, prefix) for k, prefix in by_row.items()):
                raise ValueError("duplicate standalone article start; no redraw")

    ids = np.stack([by_row[r] for r in chosen])
    assert ids.shape == (count, 64)
    out.mkdir(mode=0o700, parents=True)
    with (out / "ids.npy").open("xb") as f:
        np.save(f, ids, allow_pickle=False)
    seal = dict(
        admitted=True,
        available_after_previous=available_after,
        collisions=0,
        comparison_inputs=dict(wiki_test=TEST, play=PLAY, historical_screen=SCREEN, wiki_validation=VALID),
        doc_ends=[heads[i + 1] if i + 1 < len(heads) else len(rows) for i in map(ordinals.get, chosen)],
        eligible_after_length=len(eligible.intersection(by_row)),
        eligible_before_length=len(eligible),
        ids_sha256=sha256((out / "ids.npy").read_bytes()).hexdigest(),
        prefix_sha256=[pins[r] for r in chosen],
        previous_panels=[G30_PIN, G32_PIN, G33_PIN, G37_PIN],
        provenance=AUDITS,
        rows=chosen,
        scored=False,
        tokenizer=base["tokenizer"],
        train=TRAIN,
    )
    with (out / "seal.json").open("x") as f:
        json.dump(seal, f, sort_keys=True, allow_nan=False)
    seal_sha = sha256((out / "seal.json").read_bytes()).hexdigest()
    print(json.dumps({"admitted": True, "windows": count, "positions": count * 64, "seal": seal_sha}, sort_keys=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--g30", type=Path, required=True)
    ap.add_argument("--g32", type=Path, required=True)
    ap.add_argument("--g33", type=Path, required=True)
    ap.add_argument("--g37", type=Path, required=True)
    ap.add_argument("--count", type=int, default=14)
    if not __debug__:
        raise RuntimeError("assertions required")
    a = ap.parse_args()
    run(a.work, a.validation, a.out, a.g30, a.g32, a.g33, a.g37, a.count)
