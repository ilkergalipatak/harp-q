"""Attribute existing full-prefix service intervals; never infer shorter-prefix token latency."""
import argparse
import json
from pathlib import Path
from statistics import mean

from audit_k_tail import MANIFEST, bounded, need
from launch_k_wire import AUTH_PRIMARY

TAIL = "d7bf6464bdee52cc3fb516ae871d29086d6eef71e41e4e13c3f6f58648a015c3"


def attribute(record, names):
    read = [v for v in record["reads"] if v[1] == 2 and v[0] in names]
    upload = [v for v in record["uploads"] if v[1] == 2 and v[0] in names]
    need([v[0] for v in read] == [v[0] for v in upload] and len(read) == len(names)
         and {v[0] for v in read} == names, "missing or duplicate selected last plane")
    ns = sum(v[5]-v[3] for v in read) + sum(v[5]-v[4]+v[7]-v[6] for v in upload)
    return dict(file=sum(v[2] for v in read), body=sum(v[2] for v in upload), ns=ns)


def audit(root, digest, tail):
    clock = bounded(root/"audit.json", digest)
    old = bounded(tail, TAIL)
    need(clock["parent"] == AUTH_PRIMARY and len(clock["cases"]) == 16
         and old["manifest"] == MANIFEST and old["advance"] is False, "wrong comparison")
    names = set(old["omitted"])
    bill = [x-y for x,y in zip(old["bills"]["full"], old["bills"]["chosen"], strict=True)]
    result = {}
    for g in (2, 4):
        rows = []
        for rep in (0, 1):
            for row,h in ((1,"own"),(3,"common")):
                tag = f"p{rep}-g{g}-r{row}-{h}-trace"
                case = clock["cases"][tag]
                run = bounded(root/"out"/tag/"packet/run.json", case["run"])
                m = attribute(run["steps"][0]["scope"]["cold_copy"], names)
                need(len(names) == 16 and [m["file"], m["body"]] == bill, "different tail bill")
                rows.append((case["first"],m["ns"]/1e6))
        ms = mean(v for _,v in rows)
        result[g] = dict(direct_ms=ms, ttft_fraction=ms/mean(t for t,_ in rows),
                         pair_ms=[v for _,v in rows])
    return dict(clock=digest, tail=TAIL, file=bill[0], body=bill[1], summary=result,
                measured_shorter_prefix=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path); p.add_argument("digest"); p.add_argument("tail", type=Path)
    print(json.dumps(audit(**vars(p.parse_args())), sort_keys=True, allow_nan=False))
