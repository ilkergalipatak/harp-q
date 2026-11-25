"""Score a pinned conventional Q4_K_M on the already-frozen Mistral validation windows."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from audit_mistral_quality import IDS_SHA
from harpq.integrity import sha256_file
from harpq.mistral_quality import token_losses

GGUF='5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32'
Q6='e595c7a435895196b611809cdefde636382cc13784599af5280ffd3a66aab0bb'
PREVIOUS='39984ac9995ac93e653034bec7b1b7df503d731bf236118d861c0d481ca0e20c'


def score(a):
    digest={'q4_k_m':GGUF,'q6_k':Q6}[a.representation]
    path=a.quality/'protocol/ids.npy'
    if sha256_file(path)!=IDS_SHA or sha256_file(a.quality/'result.json')!=PREVIOUS:
        raise ValueError('wrong validation reference')
    ids=np.load(path,allow_pickle=False)
    if ids.shape!=(8,129) or ids.dtype!=np.int64:raise ValueError('incomplete windows')
    raw=a.output/'logits.f32';log=a.output/'quality.log'
    if not a.replay:
        if sha256_file(a.gguf)!=digest:raise ValueError('wrong quantized artifact')
        a.output.mkdir(mode=0o700)
        with raw.open('xb') as out,log.open('xb') as err:
            subprocess.run([a.exe,a.gguf,'33','quality'],input=' '.join(map(str,ids[:,:128].ravel())).encode(),
                           stdout=out,stderr=err,check=True)
        if 'offloaded 33/33 layers to GPU' not in log.read_text():raise ValueError('model placement not confirmed')
        with (a.output/'source.json').open('x') as f:
            json.dump(dict(gguf=digest,exe=sha256_file(a.exe),ids=IDS_SHA,logits=sha256_file(raw),
                           log=sha256_file(log)),f,sort_keys=True)
    source=json.loads((a.output/'source.json').read_text())
    if (source['gguf']!=digest or source['ids']!=IDS_SHA or source['logits']!=sha256_file(raw)
            or source['log']!=sha256_file(log) or raw.stat().st_size!=8*128*32000*4):
        raise ValueError('incomplete score evidence')
    y=np.memmap(raw,dtype='<f4',mode='r',shape=(8,128,32000))
    losses=token_losses(y,ids[:,1:]); rows=json.loads((a.quality/'result.json').read_text())['rows']
    original=a.quality/'original/logits.npy'
    if sha256_file(original)!=rows['original']['logits_sha256']:raise ValueError('wrong original')
    pred=y.argmax(-1); ref=np.load(original,mmap_mode='r',allow_pickle=False).argmax(-1)
    out=dict(gguf=digest,source=source,targets=losses.size,nll=float(losses.mean()),ppl=float(np.exp(losses.mean())),
             window_mean_nll=losses.mean(axis=1).tolist(),top1_correct=int((pred==ids[:,1:]).sum()),
             agree_with_original=int((pred==ref).sum()),prior_ppl={k:v['ppl'] for k,v in rows.items()})
    with a.result.open('x') as f:json.dump(out,f,sort_keys=True,allow_nan=False)
    print(a.representation,'on 1024 frozen targets:',{k:out[k] for k in ('nll','ppl','top1_correct')},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('quality','output','result','gguf','exe'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--replay',action='store_true')
    p.add_argument('--representation',choices=('q4_k_m','q6_k'),default='q4_k_m')
    score(p.parse_args())
