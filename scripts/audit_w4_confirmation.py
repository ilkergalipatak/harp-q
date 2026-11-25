"""Offline replay of all test logits, panel provenance, native decode and text-ordered gate."""
import argparse
from pathlib import Path
import numpy as np

from audit_compact_budget import bound,read,require
from harpq.integrity import sha256_file
from harpq.mistral_mixed import TEST_SHA,TRAIN_SHA
from harpq.mistral_quality import RECEIPT_SHA,token_losses
from harpq.w4_confirmation import CAL_AUDIT,CANDIDATE,PRIOR,PROTOCOL,check_native,confirmation_gate,restore_order
from score_llama_control import GGUF


def panel(d,ids_file,idh,lib,cal):
    ids=np.load(bound(ids_file,idh),allow_pickle=False);labels=ids[:,1:]
    require(ids.shape==(32,65) and ids.dtype==np.int64,'wrong test panel')
    losses={};hashes={};ref=None
    for mode in ('w4','balanced','original','q4_k_m','native'):
        folder=d/mode;file=folder/'report.json';row=read(file);hashes[mode]=sha256_file(file)
        require(row['mode']==mode and row['ids']==idh,'wrong representation or test panel')
        if mode=='q4_k_m':
            raw=bound(folder/'logits.f32',row['logits']);stderr=bound(folder/'stderr',row['stderr']).read_text()
            require(row['gguf']==GGUF and row['exe']=='e21a6a6f35624a85a7734f4976e0a2beb774262a113ffad292b6c43e7d789c2c'
                    and 'offloaded 33/33 layers to GPU' in stderr and 'NVIDIA GeForce RTX 4090' in stderr
                    and raw.stat().st_size==32*64*32000*4,'wrong conventional control')
            y=np.memmap(raw,dtype='<f4',mode='r',shape=(32,64,32000))
        else:
            require((row['lib'],row['calls'],row['receipt'],row['device'])==(lib,224,RECEIPT_SHA,'NVIDIA GeForce RTX 4090')
                    and (mode not in ('balanced','native') or row['candidate']==CANDIDATE),'unbound Mistral output')
            y=np.load(bound(folder/'logits.npy',row['logits']),mmap_mode='r',allow_pickle=False)
        if mode=='native':
            errors=check_native(row,y,ref,cal['io'])
            continue
        require(y.shape==(32,64,32000) and y.dtype==np.float32,'missing FP32 vocabulary row')
        if mode=='balanced':ref=y[:1,:5].copy()
        v=token_losses(y,labels)
        if mode=='q4_k_m':
            require(row['windows']==v.mean(axis=1).tolist() and row['nll']==float(v.mean()) and
                    row['ppl']==float(np.exp(v.mean())),'GGUF loss mismatch')
        else:
            cuda=np.load(bound(folder/'nll.npy',row['nll']),allow_pickle=False)
            require(cuda.shape==v.shape and cuda.dtype==np.float32 and np.allclose(cuda,v,atol=2e-5,rtol=2e-5),
                    'GPU vs independent FP64 score mismatch')
        losses[mode]=v
    return losses,dict(reports=hashes,native_max_abs=errors)


def audit(a):
    inputs=a.root/'inputs';protocol=read(bound(inputs/'protocol.json',PROTOCOL))
    require(protocol['candidate']==CANDIDATE and protocol['prior']==PRIOR and protocol['train']==TRAIN_SHA
            and protocol['test']==TEST_SHA and len(protocol['excluded'])==len(protocol['starts'])==128
            and len(protocol['panels'])==4,'invalid confirmation protocol')
    cal=read(bound(a.cal/'final-audit.json',CAL_AUDIT));parts=read(bound(a.cal/'parts/receipt.json',CANDIDATE))['parts']
    require(cal['receipt']==CANDIDATE and cal['gate']['pass'] and len(parts)==224,'calibration gate missing')
    for n,r in parts.items():bound(a.cal/'parts'/n/'manifest.json',r['manifest'])
    lib=sha256_file(a.library);require(lib==cal['library'],'unmatched native library')
    panels=[];rows=[]
    for j,idh in enumerate(protocol['panels']):
        values,record=panel(a.root/f'panel{j}',inputs/f'panel{j}.npy',idh,lib,cal)
        panels.append(values);rows.append(record)
    all_losses={k:restore_order([v[k] for v in panels]) for k in panels[0]}
    nll={k:float(v.mean()) for k,v in all_losses.items()}
    return dict(protocol=PROTOCOL,candidate=CANDIDATE,calibration=CAL_AUDIT,targets=8192,
                panels=rows,library=lib,gate=confirmation_gate(all_losses['w4'],all_losses['balanced']),
                nll=nll,ppl={k:float(np.exp(v)) for k,v in nll.items()},native_forwards=8,native_positions=20,
                native_io_per_forward=cal['io'],native_kv_bytes=[1048576,1310720])


if __name__=='__main__':
    import json
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','cal','library','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();r=audit(a)
    with a.out.open('x') as f:json.dump(r,f,sort_keys=True,allow_nan=False)
    print(r['ppl'],r['gate']['wins'],r['gate']['ci95'],r['gate']['pass'])
