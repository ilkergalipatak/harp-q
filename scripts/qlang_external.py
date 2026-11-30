"""Fixed Q4_K_M control on the same 64 windows, including an archive replay."""
import json
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from harpq import mixtral_wsl as wsl
from harpq.anchor_confirmation import EXECUTABLE
from harpq.integrity import sha256_file
from harpq.qlang import PINS
from read_budget_gguf import score_gguf
from screen_mistral_gram import GPU
from score_llama_control import GGUF

REFERENCE="6eee6ae198c2391a83fa9ea110565e1a705611e2be718fdcf0fcc6b6e142bc84"

def main(a,pins=PINS):
    if (sha256_file(a.exe),sha256_file(a.gguf),sha256_file(a.ref))!=(EXECUTABLE,GGUF,REFERENCE):
        raise ValueError("external asset changed")
    idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    results={}
    for panel,path in (("replay",a.replay),("wiki",a.wiki),("play",a.play)):
        if sha256_file(path)!=pins[panel]:raise ValueError("input changed")
        ids=np.load(path,allow_pickle=False)
        if ids.shape!=(64,65) or ids.dtype!=np.int64:raise ValueError("wrong panel")
        windows=[];parts=[]
        for j,rows in enumerate(np.split(ids,2)):
            stem=panel+str(j);piece=a.out/(stem+".npy");np.save(piece,rows,allow_pickle=False)
            d=a.out/stem
            score_gguf(SimpleNamespace(mode="q4_k_m",gguf=a.gguf,exe=a.exe,out=d),piece,sha256_file(piece))
            rec=json.loads((d/"report.json").read_bytes());windows+=rec["windows"];parts.append(sha256_file(d/"report.json"))
        row=dict(panel=pins[panel],parts=parts,windows=windows,nll=float(np.mean(windows)))
        if panel=="replay":
            row["max_window_error"]=float(np.max(np.abs(np.array(windows)-json.loads(a.ref.read_bytes())["windows"])))
            if row["max_window_error"]>.002:raise ValueError("external replay diverged")
        results[panel]=row
        print(panel,row["nll"],flush=True)
    with (a.out/"result.json").open("x") as f:json.dump(dict(exe=EXECUTABLE,gguf=GGUF,ref=REFERENCE,
        gpu=GPU,idle=idle,results=results),f,sort_keys=True,allow_nan=False)

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("exe","gguf","ref","replay","wiki","play","out"):p.add_argument(k,type=Path)
    p.add_argument("--swap",action="store_true")
    a=p.parse_args()
    from harpq.qswap import PINS as swap_pins
    with wsl.gpu_lock(GPU):main(a,swap_pins if a.swap else PINS)
