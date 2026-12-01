"""Validate admissions before any 64-key clocks; report every matched period."""
import argparse
import json
from pathlib import Path
from uuid import UUID

from audit_granite_full64 import reference_inputs,worker
from audit_granite_pair import ledger
from audit_marian_bands import GPU,read,require
from harpq.granite_full64_ahead import clock_metrics
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission


def cells(clock):
    for b,seq in (("tight",("serial","ahead","ahead","serial")),("wide",("ahead","serial","serial","ahead"))):
        for tag,arm in ([(f"p{i}",a) for i,a in enumerate(seq)] if clock else [("q","serial"),("q","ahead")]):
            yield b,f"{tag}-{arm}",arm


def numerical_gate(arms,require_pass):
    require(len(arms)==4,"incomplete qualifications")
    fields=("exact_scores","ordered_layer_routes","exact_consumed_ids","exact_argmax")
    passed=all(tuple(x[k] for k in fields)==(640,15360,640,640) for x in arms)
    if require_pass:require(passed,"numerical no-go; no clock admission")
    return passed


def audit(d,common_pin,qual_pin,clock_pin=None,*,confirmation=False):
    require(not (confirmation and clock_pin),"confirmation roster is not the clock roster")
    def roster(name,pin,expected):
        p=d/(name+".sha256");require(sha256_file(p)==pin,"changed "+name+" roster")
        seals=ledger(p);require(set(seals)==expected,"wrong "+name+" roster")
        return seals
    common=roster("common",common_pin,{"input/prompts.txt","oracle/oracle.json","oracle-idle.json",
                     *(b+"/build/native/cuda/harpq_granite_full" for b in ("tight","wide"))})
    for k,h in common.items():require(sha256_file(d/k)==h,"changed "+k)
    verify_admission(GPU,read(d/"oracle-idle.json",common["oracle-idle.json"]))
    inputs=reference_inputs(d,common,"confirmation" if confirmation else True)
    arms={};identity={};groups=set();boot=None;stop=0;times={b:[] for b in ("tight","wide")}
    phases=[(False,"qual",qual_pin)]
    if clock_pin:phases.append((True,"clock",clock_pin))
    for clock,phase,pin in phases:
        if clock:numerical_gate(arms.values(),True)
        expected={b+"/"+tag+s for b,tag,_ in cells(clock) for s in ("-idle.json","/period.json")}
        seals=roster(phase,pin,expected)
        for b,tag,arm in cells(clock):
            label=f"{b}/{tag}";adm=label+"-idle.json";obs=read(d/adm,seals[adm])
            verify_admission(GPU,obs["gpu"]);epoch=str(UUID(obs["boot"]))
            require(boot in (None,epoch),"boot changed");boot=epoch
            x,r,t=worker(d,b,tag,common|seals,inputs,ahead=arm=="ahead")
            fields=("exact_scores","ordered_layer_routes","exact_consumed_ids","exact_argmax")
            if clock:require(tuple(x[k] for k in fields)==(640,15360,640,640),f"{label} vs oracle: {x}")
            lo,hi=r["interval_ns"];gg=r["group"]
            require(gg.startswith("run-") and gg not in groups and stop<=lo<hi
                    and read_scope(d/label,r),"reused worker, missing certificate, or overlapping periods")
            stop=hi;groups.add(gg)
            ident=tuple(r[k] for k in ("scores","routes","io","history_sha","map_sha"))+(x["device_peak"],)
            require(identity.setdefault(b,ident)==ident,"different bytes, routes or device peak within cap")
            if clock:times[b].append(t)
            arms[label]=dict(**x,group=gg,interval=[lo,hi],period=seals[label+"/period.json"])
    require(identity["tight"][:2]==identity["wide"][:2] and identity["tight"][3]==identity["wide"][3],
            "different model outputs across caps")
    passed=numerical_gate([x for label,x in arms.items() if "/q-" in label],bool(clock_pin))
    result=dict(exact=passed,boot=boot,common=common_pin,qualification=qual_pin,workers=arms)
    if confirmation:result["roster"]="four-controls-six-new"
    if clock_pin:
        budgets={b:clock_metrics(ts,b) for b,ts in times.items()}
        result.update(clock=clock_pin,budgets=budgets,passes=all(v["passes"] for v in budgets.values()))
    return result


def read_scope(d,r):
    return (json.loads((d/"scope.json").read_text())=={k:r[k] for k in ("group","host_cap","swap","exe")} and
            [s for s in (d/"native.log").read_text().splitlines() if s.startswith("GNCERT")] == ["GNCERT HQGF0001 1572904"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path)
    for k in ("common","qualification"):p.add_argument(k)
    p.add_argument("--clock");p.add_argument("--confirmation",action="store_true");a=p.parse_args()
    print(json.dumps(audit(a.study,a.common,a.qualification,a.clock,confirmation=a.confirmation),sort_keys=True,allow_nan=False))
