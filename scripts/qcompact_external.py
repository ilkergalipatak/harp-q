"""Supplemental same-context cost, NOT an equal-total-memory superiority gate."""
from argparse import ArgumentParser
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import numpy as np
from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.qcompact import clock_summary
from harpq.qcompact_control import parse_steps
from harpq.qswap import PINS
from q_gate_stripes import GPU
from score_llama_control import GGUF
from anchor_private_weights import resident


def run(a):
    exe=a.study/"build/llama_qcompact_clock";gguf=a.assets/"gguf-exact/mistral-q4_k_m.gguf"
    dll=a.assets/"llama-build/bin";out=a.study/"external";out.mkdir(mode=0o700)
    if sha256_file(gguf)!=GGUF:raise ValueError("wrong Q4_K_M")
    cold=getattr(a,"cold_private",False)
    if cold:
        from harpq.anchor_private import create_copies,check_copy_identities
        from harpq.qresident import cold_scope
        from budget_scope import cold_private
        private=a.study/"private-q4";inventory={"model.gguf":(4368439488,GGUF)}
        identity=create_copies(private,inventory,{"model.gguf":gguf});gguf=private/"model.gguf"
        witness=a.study/"src/scripts/qresident_scope.py"
    paths=[exe,gguf,dll,a.parent/"lib"]
    if cold:paths.append(witness)
    ids={k:np.load(BytesIO(bound_bytes(a.swap/"panels"/(k+".npy"),PINS[k],65536)),
                    allow_pickle=False)[0,:12].tolist() for k in ("wiki","play")}
    result={};clocks={};answers={}
    for rep,counts in enumerate(((11,23),(23,11))):
        keys=list(ids) if not rep else list(reversed(ids))
        seq=[ids[k] for k in keys]
        for count in counts:
            cmd=["systemd-run","--user","--quiet","--scope","-p","MemoryMax=4G","-p","MemorySwapMax=0","--",
                 "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",a.parent]
            for p in paths:cmd.extend(["--ro-bind",p,p])
            cmd+=["--chdir","/tmp","--"]
            if cold:cmd+=["/usr/bin/python3","-I",witness]
            cmd+=[exe,gguf,str(count)]
            tag=f"{rep}-{count}";stderr=out/(tag+".stderr");stdout=out/(tag+".events")
            with wsl.gpu_lock(GPU):
                idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
                if cold:
                    files=check_copy_identities(private,inventory,identity)
                    cold_private(private,files)
                before=resident(gguf)
                if cold and before[1]:raise ValueError("GGUF private copy not cold")
                with stdout.open("x") as so,stderr.open("x") as se:
                    proc=subprocess.run(cmd,env=dict(os.environ,LD_LIBRARY_PATH=f"{dll}:{a.parent}/lib:"+os.environ.get("LD_LIBRARY_PATH","")),
                        input=" ".join(str(x) for one in seq for x in one),text=True,stdout=so,stderr=se,timeout=300)
            log=stderr.read_text()
            if proc.returncode:raise RuntimeError(log[-1800:])
            if f"offloaded {count}/33 layers to GPU" not in log:raise ValueError("missing layer count")
            def size(dev):
                matches=re.findall(rf"{dev} model buffer size =\s*([0-9.]+) MiB",log)
                if len(matches)!=1:raise ValueError("missing model buffer bytes")
                return float(matches[0])
            gpu=size("CUDA0");cpu=size("CPU_Mapped")
            # Charge only known persistent HARP payload, never observed total VRAM
            if gpu*2**20+5243>1049640960+({11:512,23:2048}[count]<<20):
                raise ValueError("reported rounded comparator weights exceed budget")
            rows=parse_steps(stdout.read_text(),seq)
            for key,steps in zip(keys,rows,strict=True):
                arm=str(count)+"-"+key
                clocks.setdefault(arm,[]).append([s["ns"] for s in steps])
                got=[s["next"] for s in steps]
                if answers.setdefault(arm,got)!=got:raise ValueError("unstable greedy output")
            result[tag]=dict(gpu=GPU,idle=idle,stdout=sha256_file(stdout),stderr=sha256_file(stderr),
                             cuda_weight_mib=gpu,mapped_weight_mib=cpu,order=keys,
                             guest_file_pages_and_resident_before=before)
            if cold:result[tag]["scope"]=cold_scope(log,before)
    record=dict(gguf=GGUF,client=sha256_file(exe),runs=result,
        clocks={k:clock_summary(v) for k,v in clocks.items()},answers=answers,panels={k:PINS[k] for k in ids})
    if cold:record["private_copy"]=identity
    with (out/"result.json").open("x") as f:json.dump(record,f,sort_keys=True,allow_nan=False)
    print(sha256_file(out/"result.json"))

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("parent","study","swap","assets"):p.add_argument(name,type=Path)
    p.add_argument("--cold-private",action="store_true",help="make/seal a separate copy, evict only its guest pages before each client")
    run(p.parse_args())
