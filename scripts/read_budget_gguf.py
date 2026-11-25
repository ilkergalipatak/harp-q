"""Secondary quality-only controls; place all layers on GPU and reset context for each window."""
import argparse
from pathlib import Path
import json
import subprocess
import numpy as np
from audit_compact_budget import bound,require
from harpq.integrity import sha256_file
from harpq.mistral_quality import token_losses
from harpq.read_budget_quality import IDS_SHA
from score_llama_control import GGUF,Q6


def run(a):
    score_gguf(a,a.inputs/'ids.npy',IDS_SHA)


def score_gguf(a,path,ids_sha,*,layers=33):
    ids=np.load(bound(path,ids_sha),allow_pickle=False)
    require(ids.shape==(32,65) and ids.dtype==np.int64,'wrong frozen input')
    digest={'q4_k_m':GGUF,'q6_k':Q6}[a.mode];bound(a.gguf,digest);a.out.mkdir(mode=0o700)
    raw=a.out/'logits.f32';log=a.out/'stderr'
    with raw.open('xb') as out,log.open('xb') as err:
        subprocess.run([a.exe,a.gguf,str(layers),'quality64'],check=True,stdout=out,stderr=err,
                       input=' '.join(map(str,ids[:,:64].ravel())).encode(),timeout=240)
    require(f'offloaded {layers}/33 layers to GPU' in log.read_text() and raw.stat().st_size==32*64*32000*4,
            'wrong placement or score count')
    y=np.memmap(raw,dtype='<f4',mode='r',shape=(32,64,32000))
    loss=token_losses(y,ids[:,1:])
    with (a.out/'report.json').open('x') as f:
        json.dump(dict(mode=a.mode,gguf=digest,exe=sha256_file(a.exe),ids=ids_sha,
               logits=sha256_file(raw),stderr=sha256_file(log),nll=float(loss.mean()),
               ppl=float(np.exp(loss.mean())),windows=loss.mean(axis=1).tolist(),
               **({'gpu_layers':layers} if layers!=33 else {})),f,sort_keys=True,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','gguf','exe','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--mode',choices=('q4_k_m','q6_k'),required=True);run(p.parse_args())
