"""Replay 32-layer sparse decode proof and actual regular + direct file-byte balance."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_qlang import read,require,MANIFEST,GPU
from harpq.anchor_shared import SHARED
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.mistral_spec import PROMPT_IDS
from harpq.qlang import depth
from harpq.qswap import MAP,bill,choose_layers,match_logits

PACK="e0aacf6ee07ea5d4420bba757fe930653e386ad7c5de2a92fdd48efc9f4cfce0"
FIT="d431e6853e8b93caf55a77fa0145720bc3adcd6eaf3b6a981f049910b6c7d9f8"


def audit(root,anchor,pins):
    index=read(anchor/"packs/manifest.json",MANIFEST)["matrices"]
    pkg=read(root/"grouped/result.json",PACK);fit=read(root/"probe/result.json",FIT)
    layers=choose_layers(fit["control"],fit["probes"])
    require(layers==fit["layers"] and pkg["map"]==MAP and pkg["manifest"]==MANIFEST)
    require(set(pkg["matrices"])=={n for n in index if n.endswith(".up_proj")})
    report={}
    for arm,k,chosen,h,g in (("old",924,[],pins[0],pins[1]),("swap",472,layers,pins[2],pins[3])):
        pair={};logit={}
        for mode,pin in (("dense",h),("physical",g)):
            d=root/(mode+"-"+arm);r=read(d/"result.json",pin)
            require((r["gpu"],r["arm"],r["mode"],r["layers"],r["manifest"],r["map"],r["probe"],
                     r["shared_manifest"],r["package"])==(GPU,arm,mode,chosen,MANIFEST,MAP,FIT,SHARED,
                     PACK if mode=="physical" else None))
            verify_admission(GPU,r["idle"]);pair[mode]=r
            logit[mode]=np.load(BytesIO(bound_bytes(d/"logits.npy",r["logits"],1<<20)),allow_pickle=False)
        err=match_logits(logit["dense"],logit["physical"]);calls=[];answers=[]
        require(all(len(r["steps"])==6 for r in pair.values()))
        extra=sum(index[f"model.layers.{i}.mlp.down_proj"]["size"][3] for i in chosen)
        regular=sum(sum(m["size"][:(2 if n.endswith(".up_proj") else depth(n,"full"))]) for n,m in index.items())+extra
        dense=sum(sum(m["size"][:depth(n,"full")]) for n,m in index.items())+extra
        tags=set(map(str,range(32)))
        for t,(a,b) in enumerate(zip(pair["dense"]["steps"],pair["physical"]["steps"],strict=True)):
            sent=PROMPT_IDS[t] if t<len(PROMPT_IDS) else answers[-1]
            require(a["input"]==b["input"]==sent and a["next"]==b["next"]==int(logit["physical"][t].argmax()))
            answers.append(a["next"])
            require(a["regular_bytes"]==dense and b["regular_bytes"]==regular and not a["pages"] and
                    a["choices"]==b["choices"] and set(b["choices"])==tags==set(b["pages"]) and
                    a["kv_bytes"]==b["kv_bytes"]==32*2*8*(t+1)*128*4)
            for i,v in b["pages"].items():
                require(v["calls"]==v["extents"] and 1<=v["calls"]<=k and v["parents"]==112 and
                        v["read"]==v["h2d"]==k*4096 and b["choices"][i]["pages"]==k)
            calls.append(sum(v["calls"] for v in b["pages"].values()))
        page_bytes=32*k*4096
        require(extra+page_bytes==bill(924,0))
        report[arm]=dict(max_logit_error=err,greedy=answers[len(PROMPT_IDS)-1:],
            steps=6,matched_layer_plans=192,direct_page_bytes_per_step=page_bytes,
            optional_page_h2d_per_step=page_bytes,down_extra_per_step=extra,regular_per_step=regular,
            all_projection_bytes_per_step=regular+page_bytes,physical_calls=calls,
            resident_shared_gpu_bytes=pair["physical"]["shared_gpu"],catalog_open_bytes=sum(
                v["table_bytes"] for v in pkg["matrices"].values()),
            peak_reserved=pair["physical"]["peak_reserved"])
    require(report["old"]["all_projection_bytes_per_step"]==report["swap"]["all_projection_bytes_per_step"])
    return report


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("study",type=Path)
    p.add_argument("anchor",type=Path);p.add_argument("pins",nargs=4);a=p.parse_args()
    print(json.dumps(audit(a.study,a.anchor,a.pins),sort_keys=True,allow_nan=False))
