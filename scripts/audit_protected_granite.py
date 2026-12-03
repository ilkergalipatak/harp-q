"""Translate previously used Granite train windows into shared raw article IDs."""
from bisect import bisect_right
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from audit_protected_train import TRAIN, checked
from wiki_document_roster import heading_offsets

PANELS = {
    "dev/panel.json": "c1134881bcd0126ae7536b73e1fabe0c9259553a6fa00468040901b011b0670c",
    "group-dev/panel.json": "187723548b7ec5f3c4d7baf12fadf22df8b8e3e41208db3c1ae85d117de0b437",
    "native-granite-v1/workload16-v1/input/prompts.json": "c4bef186e7f7648989dbe04e73492fd09665d79414686ac928f6481f2a482fd5",
    "native-granite-v1/context32-v1/input/prompts.json": "76f45a67fdfb4cce83c68cd7785927107bb7f5039204933bcf7fb34b215eeac6",
    "native-granite-v1/context32-v1/cert-clock-v1/panel.json": "1e7590c772916eefb9e53e1de551ba29d9053e756e9d4f5eef864c32efcffdec",
}
TOK = {"tokenizer.json": "4aa94164a898c41c89c347f753c08a82b52e620f",
       "tokenizer_config.json": "e72c686d55d39777040cda554da071a1df3c3f38",
       "special_tokens_map.json": "7dec8d5885c2e56764c4416d6fa4e1baa024b139",
       "config.json": "745881f0ef9ec8ff8d969a410ab25671854c8a41"}


def audit(root):
    source = root/"anchor-allocate.LRK8uR/train.parquet"
    checked(source, TRAIN)
    g = root/"full-moe-granite.tlr6Nm"
    for name, pin in TOK.items():
        checked(g/"assets"/name, pin)
    tok = AutoTokenizer.from_pretrained(g/"assets", local_files_only=True, trust_remote_code=False)
    rows = pq.read_table(source, columns=["text"])["text"].to_pylist()
    heads = heading_offsets(rows)
    starts = np.r_[0, np.cumsum([len(row)+2 for row in rows[:-1]])]
    first = starts.searchsorted(heads)
    if not np.array_equal(starts[first], heads):
        raise ValueError("heading boundary changed")
    enc = tok("\n\n".join(rows), add_special_tokens=False, truncation=False, return_offsets_mapping=True)
    ids, offsets = np.asarray(enc.input_ids), np.asarray(enc.offset_mapping)
    if ids.shape != (2991040,) or offsets.shape != (len(ids), 2) or np.any(np.diff(offsets, axis=0) < 0):
        raise ValueError("wrong Granite corpus or offsets")
    used, counts = set(), {}
    for rel, pin in PANELS.items():
        rec = json.loads(checked(g/"progressive-1"/rel, pin))
        if rec.get("sha", rec.get("source")) != TRAIN:
            raise ValueError("not the frozen train source")
        windows = rec.get("rows", rec.get("prompts"))
        for s, row in zip(rec["starts"], windows, strict=True):
            prefix = 8 if "rows" in rec else 0  # archived past8 uses the preceding eight source IDs too.
            if s < prefix or not np.array_equal(row, ids[s:s+len(row)]):
                raise ValueError("Granite training positions changed")
            low = bisect_right(heads, int(offsets[s-prefix, 0]))-1
            high = bisect_right(heads, int(offsets[s+len(row)-1, 1])-1)-1
            used.update(int(first[i]) for i in range(max(0, low), high+1))
        counts[rel] = len(windows)
    return dict(source=TRAIN, tokenizer=TOK, tokens=len(ids), panels=PANELS,
                window_counts=counts, article_rows=sorted(used), score_files_opened=0)


if __name__ == "__main__":
    print(json.dumps(audit(Path.cwd().parent), sort_keys=True))
