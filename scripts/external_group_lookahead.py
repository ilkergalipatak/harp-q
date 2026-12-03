"""Conditional external replication: eight fresh Q4 histories and four fresh lookahead scopes."""
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import numpy as np
from harpq.integrity import sha256_file as H
from harpq.mixtral_wsl import verify_admission
from audit_ram_exchange import load,GPU,PARENT
from audit_group_lookahead import cell,clock
from budget_scope import cold_private
from lane_replication import compare
from reclaim_trial import scope_result,native_steps

ORDER=("q40","q41","a0","a1","q42","q43","q44","q45","a2","a3","q46","q47")
WAVE_ALLOCATOR={"MALLOC_MMAP_THRESHOLD_":"131072","MALLOC_TRIM_THRESHOLD_":"131072"}
DEFAULT_ALLOCATOR=dict.fromkeys((*WAVE_ALLOCATOR,"MALLOC_ARENA_MAX","GLIBC_TUNABLES"))


def native(p,row,fr):
    tag=f"q.0.{row}";pins=load(fr/"report.json")["pins"]
    assert H(fr/"report.json")==PARENT and H(fr/tag/"receipt.json")==pins[tag+"/receipt.json"]
    old=load(fr/tag/"receipt.json");v=load(p/"receipt.json")
    for k in ("period","row","replication","gpu","layers","ids","wire","pins","instrument","raw","envelope"):
        assert old[k]==v[k],k
    assert (v["gpu"],v["layers"],v["row"],v["period"],v["replication"],v["envelope"])==(GPU,14,row,0,True,[1536<<20,0])
    assert int((p/"cold-pages").read_text())==1066514
    assert H(p/"raw.f32")==v["raw"]==pins[tag+"/raw.f32"]
    assert H(p/"board.csv")==v["board"] and H(p/"native.log")==v["log"]
    log=(p/"native.log").read_text()
    assert re.findall(r"offloaded (\d+)/33 layers to GPU",log)==["14"]
    ms,io=native_steps(log);assert v["ms"]==ms[1:]
    samples=[s.split(", ") for s in (p/"board.csv").read_text().splitlines()]
    assert samples and all(u==GPU and m.isdecimal() for u,m in samples)
    peak=max(int(m) for _,m in samples);assert peak==v["peak"]
    verify_admission(GPU,v["idle"]);s=load(p/"scope.json")
    assert s["status"]==0 and s["after"]["scope"]==v["scope"]!=old["scope"]
    lim=scope_result(s["before"],s["after"]);assert 0<v["host"]<=lim["peak"]
    return dict(scope=v["scope"],board=peak,host=lim["peak"],within=not lim["over"] and peak<=2560,
                data={row:(sum(ms)/1000,ms[1:])},guest=io,
                pins={n:H(p/n) for n in ("scope.json","board.csv","receipt.json","cold-pages","raw.f32","native.log")})


def parent(la):
    v=load(la/"report.json")
    assert all(v["comparisons"][m]["pass"] for m in ("inc","serial"))
    assert H(la/"witness.json")==v["witness"]
    return v


def config(middle,loan=False,wave=False):
    if wave not in (False,True,"default","cold") or sum((middle,loan,bool(wave)))>1:
        raise ValueError("unknown or non-unique candidate")
    if not (middle or loan or wave):return parent,clock,cell,"ahead","run_group_lookahead.py"
    if wave=="cold":
        from cold_loan_panel import cell as proof_cell
        def proof_clock():
            return json.loads(sp.check_output([sys.executable,Path(os.environ["CL"])/"cold_loan_panel.py","clock"]))
    elif wave=="default":from default_ticket_panel import cell as proof_cell,clock as proof_clock
    elif wave:from audit_rolling_ticket import cell as proof_cell,clock as proof_clock
    elif loan:from audit_down_loan import cell as proof_cell,clock as proof_clock
    else:from audit_middle_proof import cell as proof_cell,clock as proof_clock
    def gate(root):
        v=load(root/"report.json")
        assert all(v["comparisons"][m]["pass"] for m in ("base","serial"))
        assert H(root/"witness.json")==v["witness"] and H(root/"faults.json")==v["faults"]
        if wave=="cold":assert load(root/"witness.json").get("qualifies") is True
        return v
    return gate,proof_clock,proof_cell,"early",("run_cold_loan.py" if wave=="cold" else "run_rolling_ticket.py" if wave else "run_down_loan.py" if loan else "run_middle_proof.py")


def audit(la,ext,fr,*,middle=False,loan=False,wave=False):
    gate,_,check,mode,_=config(middle,loan,wave)
    gate(la);out={};rows={"ahead":{},"q4":{}};scopes=set();perf={}
    for key in ORDER:
        n=int(key[1:]);p=ext/key
        if key.startswith("a"):
            q=check(p,mode,n);arm="ahead"
            v=dict(scope=q["scope"],board=q["board"],host=q["host"]["peak"],within=True,
                   data=q["data"],guest=list(q["bills"].values()),pins=q["pins"])
        else:v=native(p,n,fr);arm="q4"
        if wave:
            assert load(p/"allocator.json")==(DEFAULT_ALLOCATOR if wave in ("cold","default") else WAVE_ALLOCATOR)
            v["pins"]["allocator.json"]=H(p/"allocator.json")
        assert v["scope"] not in scopes;scopes.add(v["scope"]);rows[arm].update(v["data"]);out[key]=v
    for arm,table in rows.items():
        durations=[s for s,_ in table.values()];decode=[x for _,d in table.values() for x in d]
        group=[v for k,v in out.items() if k[0]==arm[0]]
        perf[arm]=dict(request_s=float(np.median(durations)),decode_ms=np.quantile(decode,[.5,.95]).tolist(),
                       mean_ms=float(np.mean(decode)),host=max(v["host"] for v in group),board=max(v["board"] for v in group))
    return dict(parent=H(la/"report.json"),metrics=perf,cells=out,
                comparison=compare(rows["ahead"],rows["q4"],all(v["within"] for v in out.values())))


def launch(la,ext,fr,*,middle=False,loan=False,wave=False):
    gate,replay,check,mode,worker=config(middle,loan,wave)
    old=gate(la)
    assert json.dumps(replay(),sort_keys=True,allow_nan=False)+"\n"==(la/"report.json").read_text()
    assert old["witness"]==H(la/"witness.json") and os.environ["CUDA_VISIBLE_DEVICES"]==GPU
    ext.mkdir(mode=0o700);gg=Path(os.environ["ROOTR"])/"mistral-external-history-v1/private/q4.gguf"
    assert H(gg)=="5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32"
    py=sys.executable;rc=Path(os.environ["RC"])
    env=dict(os.environ,G=str(gg),THIN_HOST_MIB="1536",OMP_WAIT_POLICY="PASSIVE",OMP_DYNAMIC="FALSE")
    knobs=DEFAULT_ALLOCATOR if wave in ("cold","default") else WAVE_ALLOCATOR
    if wave:
        for k,val in knobs.items():
            if val is None:env.pop(k,None)
            else:env[k]=val
    program=(Path(os.environ["WV"]) if wave=="default" else la)/worker
    cmd=["systemd-run","--user","--scope","--quiet","-p","MemoryHigh=1472M","-p","MemoryMax=1536M",
         "-p","MemorySwapMax=0","--",py,str(rc/"reclaim_scope.py"),py,"-u"]
    for key in ORDER:
        p=ext/key;p.mkdir(mode=0o700);n=key[1:]
        if wave:
            with (p/"allocator.json").open("x") as f:json.dump({k:env.get(k) for k in knobs},f,sort_keys=True)
        if key[0]=="q":
            with (p/"cold-pages").open("x") as f:print(cold_private(gg.parent,[gg]),file=f)
            sp.run(cmd+[str(fr/"run_thin_qfour.py"),"0",n,"--step-io","--replication"],cwd=p,env=env,check=True)
            native(p,int(n),fr)
        else:
            with (p/"board.csv").open("x") as f:
                mon=sp.Popen(["nvidia-smi","-i",GPU,"--query-gpu=uuid,memory.used","--format=csv,noheader,nounits","-lms","100"],stdout=f)
                try:sp.run(cmd+[str(program),n,mode]+(["clock"] if wave=="cold" else []),cwd=p,env=env,check=True)
                finally:mon.terminate();mon.wait(timeout=10)
            check(p,mode,int(n))
        print("sealed",key,flush=True)
    with (ext/"report.json").open("x") as f:print(json.dumps(audit(la,ext,fr,middle=middle,loan=loan,wave=wave),sort_keys=True,allow_nan=False),file=f)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("research checks require assertions")
    prefix,_,action=sys.argv[1].rpartition("-")
    if len(sys.argv)!=2 or prefix not in ("","middle","loan","wave","default","cold") or action not in ("launch","audit"):
        raise ValueError("expected launch or audit (optionally middle-, loan-, wave- or default-prefixed)")
    root=Path(os.environ[{"":"LA","middle":"MP","loan":"DL","wave":"WV","default":"PC","cold":"CL"}[prefix]]);fr=Path(os.environ["FR"]);ext=root/"external"
    args=dict(middle=prefix=="middle",loan=prefix=="loan",wave=prefix if prefix in ("default","cold") else prefix=="wave")
    if action=="launch":launch(root,ext,fr,**args)
    else:print(json.dumps(audit(root,ext,fr,**args),sort_keys=True,allow_nan=False))
