"""Validate all seven pinned archives and score free generation after inference."""
import argparse
from itertools import takewhile
import json
from pathlib import Path
import sys

import numpy as np
from audit_marian_bands import GPU, SEAL, read, require
from audit_marian_wmt_teacher import CAL, PANEL, ARMS
from harpq.marian_assets import FILES, verify_asset
from harpq.marian_generate import validate_row
from harpq.wmt_chrf import paired_chrf, score, stats
from prepare_marian_bands import save

ALL=(*ARMS,"stream","teacher-stream")
TEACHER_AUDIT="8aa292d4d2c990875f1e2d605730f8513a821947ecb0d4da12242dc3dadeda7e"


def score_witness(w,teacher):
    cells={k:dict(chrf2=float(score(np.sum(v,0))),**w["counts"][k]) for k,v in w["stats"].items()}
    # Evaluate controls and deployed path separately, even if their histories split.
    contrasts={}
    for arm in ("dynamic","stream"):
        contrasts[arm]={k:paired_chrf(w["docs"],w["stats"][arm],w["stats"][k]) for k in ("static","fp32")}
    # The NLL gate for the physical path uses its actual measured target losses.
    from harpq.wmt_panel import paired
    nll={"dynamic":teacher["dynamic_vs"],"stream":{}}
    for k in ("static","fp32"):
        nll["stream"][k]=paired(w["docs"],w["target_counts"],w["loss_sums"]["stream"],w["loss_sums"][k])
    gates={a:dict(static_superiority=bool(contrasts[a]["static"]["lower95"]>0 and nll[a]["static"]["upper95_nll"]<0),
                  fp32_noninferiority=bool(contrasts[a]["fp32"]["lower95"]>=-1 and nll[a]["fp32"]["upper95_ppl_ratio"]<=1.01))
           for a in contrasts}
    return dict(cells=cells,contrasts=contrasts,gates=gates,stream_teacher_vs=nll["stream"],parity=w["parity"],
                io=w["io"],pins=w["pins"],panel=PANEL,teacher_audit=TEACHER_AUDIT)


def witness(a):
    from transformers import MarianTokenizer
    panel=read(a.wm/"panel.json",PANEL)["rows"]
    ta=read(a.wm/"teacher-audit.json",TEACHER_AUDIT)
    require(len(panel)==256 and len(set(r["doc"] for r in panel))==170,"wrong panel")
    for k,v in FILES.items():
        if k!="pytorch_model.bin":
            verify_asset(a.assets/k,*v)
    tok=MarianTokenizer.from_pretrained(a.assets,local_files_only=True)
    runs, counts, sufficient, io = {}, {}, {}, {}
    for arm,pin in zip(ALL,a.pins,strict=True):
        where=a.root/arm
        m=read(where/"manifest.json",pin)
        teacher=arm=="teacher-stream"
        physical=teacher or arm=="stream"
        from run_marian_wmt_generate import VIEWS
        require((m["arm"],m["gpu"],m["panel"],m["cal"],m["core"],m["teacher"],m["streamed"],m["view"])
                ==(arm,GPU,PANEL,CAL,SEAL,teacher,physical,VIEWS["teacher-stream" if teacher else "free"]),
                "wrong archive")
        rows=[]
        for n,sha in zip(range(16,257,16),m["parts"],strict=True):
            part=read(where/f"part-{n:03}.json",sha)
            require(len(part)==16,"incomplete part")
            rows.extend(part)
        for ref,r in zip(panel,rows,strict=True):
            validate_row(ref,r,arm)
        runs[arm]=rows
        if physical:
            file,h2d=map(int,np.sum([r["file_h2d"] for r in rows],0))
            io[arm]=dict(steps=sum(len(r["ids"]) for r in rows),file=file,h2d=h2d,
                         logical_codes=h2d,reads=file//40960)
        if not teacher:
            counts[arm]=dict(tokens=sum(len(r["ids"]) for r in rows),cap_hits=sum(r["capped"] for r in rows))
            sufficient[arm]=[stats(tok.decode(r["ids"],skip_special_tokens=True,clean_up_tokenization_spaces=False,
                                               use_source_tokenizer=False),ref["target"]).tolist()
                             for ref,r in zip(panel,rows,strict=True)]
    equal_ids=equal_bands=shared=shared_set=0
    first=[]
    for d,s in zip(runs["dynamic"],runs["stream"],strict=True):
        n=sum(1 for _ in takewhile(lambda x:x[0]==x[1],zip(d["ids"],s["ids"])))
        same=d["ids"]==s["ids"]
        equal_ids+=int(same);equal_bands+=int(d["bands"]==s["bands"])
        steps=min(n+1,len(d["ids"]),len(s["ids"]))
        a1=np.frombuffer(bytes.fromhex(d["bands"]),dtype="u1").reshape(-1,6)[:steps]
        a2=np.frombuffer(bytes.fromhex(s["bands"]),dtype="u1").reshape(-1,6)[:steps]
        shared+=steps*6;shared_set+=int((a1==a2).sum())
        if not same:
            first.append([s["id"],n+1])
    sums={k:[] for k in ("stream","static","fp32")}
    for k in ("static","fp32","dynamic"):
        rows=read(a.wm/"teacher"/(k+".json"),ta["pins"][ARMS.index(k)])["rows"]
        require([z["id"] for z in rows]==[z["id"] for z in panel],"wrong teacher IDs")
        if k=="dynamic":
            dense=rows
        else:
            sums[k]=[sum(z["loss"]) for z in rows]
    streamed=runs["teacher-stream"]
    sums["stream"]=[sum(z["loss"]) for z in streamed]
    err=np.abs(np.concatenate([z["loss"] for z in dense])-np.concatenate([z["loss"] for z in streamed]))
    teacher_top=int((np.concatenate([z["top1"] for z in dense])==np.concatenate([z["ids"] for z in streamed])).sum())
    parity=dict(free_identical_segments=equal_ids,free_identical_band_sequences=equal_bands,
                identical_bands_same_prefix=shared_set,comparable_bands=shared,first_differences=first,
                teacher_top1=teacher_top,teacher_targets=len(err),teacher_max_abs_target_nll=float(err.max()),
                teacher_mean_abs_target_nll=float(err.mean()))
    for k in sufficient:
        counts[k]["identical_ids_to_static"]=sum(r["ids"]==s["ids"] for r,s in zip(runs[k],runs["static"],strict=True))
    return dict(stats=sufficient,counts=counts,io=io,parity=parity,loss_sums=sums,docs=[r["doc"] for r in panel],
                target_counts=[len(r["tgt"]) for r in panel],pins=a.pins),ta


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("wm","root","assets","spm","witness","result"):
        p.add_argument(key,type=Path)
    p.add_argument("pins",nargs=7)
    a=p.parse_args();sys.path.append(str(a.spm))
    w,t=witness(a)
    save(a.witness,w);save(a.result,score_witness(w,t))
