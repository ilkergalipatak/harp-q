"""Audit the four pre-registered physical requests against sealed G21, then compare time."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

from harpq.mistral_spec import PROMPT_IDS
from harpq.paid_extents import ranges
from harpq.protected_generation import compare


TAGS = ("1-single","2-merged","3-merged","4-single")
BASE = "efe50786b26c175ae871b774b78f0f2b9cb05c3bc0042fbadd978e83709e81ac"


def checked(path, pin):
    data = path.read_bytes()
    if sha256(data).hexdigest()!=pin:
        raise ValueError(f"unsealed artifact {path.name}")
    return json.loads(data)


def check_calls(trace, calls, mode):
    if mode == "single":
        wanted = [tuple(row[1:]) for row in trace]
    elif mode == "merged":
        order = {tuple(row):i for i,row in enumerate(trace)}
        plan = ranges(trace,"split",14,8<<20)
        plan.sort(key=lambda r:min(order[tuple(f)] for f in r[3]))
        wanted = [tuple(row[:3]) for row in plan]
    else:
        raise ValueError("unexpected live mode")
    if wanted != list(map(tuple,calls)):
        raise ValueError("not the exact paid physical ranges in first-demand order")


def decision(samples):
    if len(samples)!=4 or any(len(s)!=3 or any(type(n)!=int or n<=0 for n in s) for s in samples):
        raise ValueError("require exactly the predeclared three decode times per run")
    m = list(map(median,samples))
    pairs = [(m[0],m[1]),(m[3],m[2])]
    return dict(median_forward_ms=[v/1e6 for v in m],
                gain_percent=[100*(s-c)/s for s,c in pairs],
                keep_as_default=all(100*c<=95*s for s,c in pairs))


def audit(root, prior):
    ref = checked(prior/"split.json",BASE)
    original = checked(prior/"split-trace.json",ref["trace"])
    runs, samples = {}, []
    for tag in TAGS:
        d = root/tag
        files = {f:h for h,f in [l.split() for l in (d/"receipt.sha256").read_text().splitlines()]}
        if set(files)!={"split.json","split-trace.json"}:
            raise ValueError("wrong receipt file set")
        r = checked(d/"split.json",files["split.json"])
        mode = tag.split("-")[1]
        if (r["io_mode"]!=mode or r["arm"]!="split" or r["quality_scored"] or
            r["host_peak"]>4<<30 or r["gpu_reserved"]>4<<30 or
            any(r[k]!=ref[k] for k in ("prompt","sources","fit","startup","generated","gpu","trace"))):
            raise ValueError("changed experiment conditions")
        trace = checked(d/"split-trace.json",files["split-trace.json"])
        if (trace!=original or len(trace)!=7 or
                compare(ref["steps"],r["steps"],PROMPT_IDS,4)!=r["generated"]):
            raise ValueError("changed G21 decisions, outputs or logical reads")
        for st,old,events in zip(r["steps"],ref["steps"],trace,strict=True):
            if any(st[k]!=old[k] for k in ("gates","gate_h2d","common","common_cache")):
                raise ValueError("changed traffic or residency")
            check_calls(events,st["direct_calls"],mode)
            if not 0 < st["io_ns"] <= st["forward_ns"] <= st["verified_step_ns"]:
                raise ValueError("wrong timer scope")
        decode=r["steps"][4:7]
        samples.append([st["forward_ns"] for st in decode])
        runs[tag]=dict(receipt=files["split.json"], calls=[len(s["direct_calls"]) for s in r["steps"]],
                       decode_io_ms=[st["io_ns"]/1e6 for st in decode],
                       decode_forward_ms=[st["forward_ns"]/1e6 for st in decode],
                       host_peak=r["host_peak"],gpu_reserved=r["gpu_reserved"])
    return dict(runs=runs,comparison=decision(samples),reference=BASE,quality_scored=False)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2])),sort_keys=True))
