"""Replay the supplemental comparator from pinned event transcripts and stderr."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import re
import numpy as np
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.qcompact import clock_summary
from harpq.qcompact_control import parse_steps
from harpq.qswap import PINS
from audit_qlang import GPU, read, require
from score_llama_control import GGUF

def audit(root,swap,pin):
    r=read(root/"result.json",pin);require(r["gguf"]==GGUF)
    keys=("wiki","play")
    require(r["panels"]=={k:PINS[k] for k in keys})
    ids={k:np.load(BytesIO(bound_bytes(swap/"panels"/(k+".npy"),PINS[k],65536)),
                   allow_pickle=False)[0,:12].tolist() for k in keys}
    data={};answers={}
    for rep,counts in enumerate(((11,23),(23,11))):
        order=list(keys if rep==0 else reversed(keys))
        for count in counts:
            tag=f"{rep}-{count}";record=r["runs"][tag]
            verify_admission(GPU,record["idle"]);require(record["order"]==order and record["gpu"]==GPU)
            total,resident=record["guest_file_pages_and_resident_before"]
            require(total==(4368439488+4095)//4096 and 0<=resident<=total)
            text=bound_bytes(root/(tag+".events"),record["stdout"],4096).decode("ascii")
            stderr=bound_bytes(root/(tag+".stderr"),record["stderr"],1<<20).decode()
            if "private_copy" in r:
                from harpq.qresident import cold_scope
                require(r["private_copy"]["model.gguf"]["sha"]==GGUF and
                        cold_scope(stderr,[total,resident])==record["scope"])
            require(f"offloaded {count}/33 layers to GPU" in stderr)
            for dev,field in [("CUDA0","cuda_weight_mib"),("CPU_Mapped","mapped_weight_mib")]:
                found=re.findall(rf"{dev} model buffer size =\s*([0-9.]+) MiB",stderr)
                require(len(found)==1 and float(found[0])==record[field])
            require(record["cuda_weight_mib"]*2**20+5243<=1049640960+({11:512,23:2048}[count]<<20))
            for k,steps in zip(order,parse_steps(text,[ids[k] for k in order]),strict=True):
                key=str(count)+"-"+k
                data.setdefault(key,[]).append([s["ns"] for s in steps])
                choices=[s["next"] for s in steps]
                require(answers.setdefault(key,choices)==choices)
    clocks={k:clock_summary(arr) for k,arr in data.items()}
    require(clocks==r["clocks"] and answers==r["answers"])
    return clocks

if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("swap",type=Path)
    p.add_argument("pin");a=p.parse_args();print(json.dumps(audit(a.root,a.swap,a.pin),sort_keys=True))
