"""Admission audit: no G27 run on an unmatched trajectory or incomplete profiler."""
import json
from pathlib import Path
import sys

from audit_live_extents import BASE,checked,check_calls,compare,PROMPT_IDS


def audit(folder,prior):
    files={f:h for h,f in (line.split() for line in (folder/"receipt.sha256").read_text().splitlines())}
    r=checked(folder/"split.json",files["split.json"])
    p=checked(folder/"profile.json",files["profile.json"])
    b=checked(prior/"split.json",BASE)
    traces=checked(folder/"split-trace.json",files["split-trace.json"])
    if (r["io_mode"]!="single" or r["quality_scored"] or
            any(r[k]!=b[k] for k in ("trace","sources","gpu","prompt","fit","startup","generated")) or
            len(traces)!=7 or traces!=checked(prior/"split-trace.json",b["trace"]) or
            compare(r["steps"],b["steps"],PROMPT_IDS,4)!=b["generated"]):
        raise ValueError("profile changed ancestry, model inputs or output")
    for row,old,trace in zip(r["steps"],b["steps"],traces,strict=True):
        if any(row[k]!=old[k] for k in ("common","common_cache","gates","gate_h2d")):
            raise ValueError("profile changed paid weights")
        check_calls(trace,row["direct_calls"],"single")
    step=r["steps"][4]
    phase=p["exclusive_ns"]
    counts=p["calls"]
    if (p["pos"]!=4 or (p["input"],p["top"])!=(step["input"],step["top"]) or
            sum(phase.values())!=p["wall_ns"] or min(phase.values())<0 or
            not 0<step["verified_step_ns"]<=p["wall_ns"]<step["verified_step_ns"]*1.02 or
            counts["gate file read and copy"]!=len(step["direct_calls"]) or
            phase["gate file read and copy"]<step["io_ns"] or
            [counts[k] for k in ("parent unpack","middle unpack","gate upload","gate product dispatch or wait")]
            !=[448,357,889,665]):
        raise ValueError("incomplete scope accounting")
    fraction=(phase["parent unpack"]+phase["middle unpack"])/p["wall_ns"]
    return dict(result=files["split.json"],profile=files["profile.json"],share=fraction,
                admit_literal=fraction>=.40,wall_s=p["wall_ns"]/1e9,phases_s={k:v/1e9 for k,v in phase.items()})


if __name__=="__main__":
    print(json.dumps(audit(*map(Path,sys.argv[1:])),sort_keys=True))
