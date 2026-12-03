"""Verify three sealed independent trajectories, then decode the generated IDs for reporting."""
import argparse
from hashlib import file_digest,sha1,sha256
import json
from pathlib import Path

from harpq.mistral_spec import PROMPT_IDS,TOKENIZER_FILES
from protected_generation import compare


def checked(path,pin):
    with path.open("rb") as f:
        if file_digest(f,"sha256").hexdigest()!=pin:
            raise ValueError(f"incorrect sealed artifact: {path.name}")
    return json.loads(path.read_bytes())


def audit(root, tokdir, pins):
    from transformers import AutoTokenizer
    from price_online_lease import catalog,PLAN,checked as catalog_json
    import numpy as np
    from protected_jit import verify_reads
    from protected_seek import verify_seek_reads
    reports={k:checked(root/(k+".json"),pin) for k,pin in pins.items()}
    split=reports["split"]
    for name,r in reports.items():
        if (r["arm"]!=name or r["prompt"]!=list(PROMPT_IDS) or r["quality_scored"]
                or r["fit"]!=split["fit"] or r["startup"]!=182312960):
            raise ValueError("wrong mode, prompt, prior or startup accounting")
        tokens=compare(split["steps"],r["steps"],PROMPT_IDS,4)
        if r["generated"]!=tokens:
            raise ValueError("uncertified generated IDs")
    bundled=np.zeros(448,dtype=bool)
    bundled[catalog_json("../budget.json",PLAN)["dual"]["group_ids"]]=True
    costs={}
    for arm in ("split","seekable"):
        r=reports[arm]
        traces=checked(root/(arm+"-trace.json"),r["trace"])
        n,index=catalog(arm)
        total=r["startup"]
        groups=[]
        # Reconstruct split choices from actual upgrade extents, not from model-side masks.
        split_trace=checked(root/"split-trace.json",split["trace"])
        for step,trace,st in zip(r["steps"],traces,split_trace,strict=True):
            mask=np.zeros(448,dtype=bool)
            for k,s,o,length in st:
                if k>=0 and s==(1 if k//14%2 else 2):
                    mask[k]=True
            if sha256(mask.tobytes()).hexdigest()!=step["mask"]:
                raise ValueError("mask hash isn't the actual split demand")
            m=mask.reshape(32,14)
            bill=(verify_reads(m,trace,index,n,(84,133)) if arm=="split" else
                  verify_seek_reads(m,bundled.reshape(32,14),trace,index,n,(84,133)))
            if bill!=step["gates"] or step["common"]!=(2071461888 if step["pos"]==0 else 597491712):
                raise ValueError("incorrect physical totals")
            total+=bill["total"]+step["common"]
            groups.append(len(trace))
        costs[arm]=dict(startup=r["startup"],file_total=total,gate_reads=groups,
                        gate_file=sum(row["gates"]["total"] for row in r["steps"]),
                        gate_h2d=sum(row["gate_h2d"] for row in r["steps"]),
                        common_file=sum(row["common"] for row in r["steps"]),
                        host_peak=r["host_peak"],gpu_reserved=r["gpu_reserved"])
    if set(p.name for p in tokdir.iterdir()) != set(TOKENIZER_FILES):
        raise ValueError("unrecognized tokenizer file set")
    for name,pin in TOKENIZER_FILES.items():
        raw=(tokdir/name).read_bytes()
        h=sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw) if len(pin)==40 else sha256(raw)
        if h.hexdigest()!=pin:
            raise ValueError("incorrect tokenizer identity")
    tok=AutoTokenizer.from_pretrained(tokdir,local_files_only=True,trust_remote_code=False)
    if tok.encode("The sky is",add_special_tokens=True)!=list(PROMPT_IDS):
        raise ValueError("prompt-token mismatch")
    return dict(pins=pins,prompt="The sky is",generated=tokens,
                text=tok.decode([*PROMPT_IDS,*tokens],skip_special_tokens=True),costs=costs,
                forwards=len(split["steps"]),logits_per_forward=32000,kvs_per_forward=64,
                different_masks=len({row["mask"] for row in split["steps"]}),quality_scored=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("tokenizer",type=Path)
    for k in ("split","seekable","native"):
        ap.add_argument("--"+k,required=True)
    args=ap.parse_args()
    print(json.dumps(audit(args.root,args.tokenizer,{k:getattr(args,k) for k in ("split","seekable","native")}),sort_keys=True))
