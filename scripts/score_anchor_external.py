"""Full-offload llama.cpp Q4_K_M: matched score replay first, then both sealed panels."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_quality import token_losses
from audit_mistral_anchor import ARCHIVE,PANEL
from read_budget_gguf import score_gguf
from run_anchor_allocation import panel,SEAL,write
from score_llama_control import GGUF
from screen_mistral_gram import GPU,check


def run(a,*,panel_seal=SEAL):
    idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    check(sha256_file(a.gguf)==GGUF,'conventional weight bytes differ')
    archive=json.loads(bound_bytes(a.archive,ARCHIVE,1<<20));seal=json.loads(bound_bytes(a.panels/'seal.json',panel_seal,65536))
    a.out.mkdir(mode=0o700)
    for key,path,h in [('replay',a.old,PANEL)]+[(k,a.panels/(k+'.npy'),seal[k]['file']) for k in ('wiki','play')]:
        ids=panel(path,h,64); losses=[];reports=[]
        for i in range(2):
            half=a.out/f'{key}-{i}.npy'; np.save(half,ids[i*32:i*32+32],allow_pickle=False)
            dest=a.out/f'{key}-{i}'
            score_gguf(SimpleNamespace(mode='q4_k_m',gguf=a.gguf,exe=a.exe,out=dest),half,sha256_file(half))
            report=dest/'report.json';r=json.loads(report.read_bytes());reports.append(sha256_file(report))
            losses.extend(r['windows'])
        loss=np.asarray(losses)
        delta=float(np.max(np.abs(loss-archive['arms']['q4_k_m']['windows']))) if key=='replay' else None
        write(a.out/f'{key}.json',dict(panel=h,windows=losses,nll=float(loss.mean()),ppl=float(np.exp(loss.mean())),
              reports=reports,gguf=GGUF,executable=sha256_file(a.exe),gpu=GPU,idle=idle,max_old_delta=delta))
        if delta is not None:check(delta<=.002,'external backend differs from validated Q4 replay')
        print('external done',key,delta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('gguf','exe','panels','old','archive','out'):p.add_argument(k,type=Path)
    with wsl.gpu_lock(GPU):run(p.parse_args())
