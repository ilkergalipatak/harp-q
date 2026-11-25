"""Freeze new held-out intervals or score their dense causal precision histories offline."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from audit_mistral_quality import IDS_SHA
from harpq.integrity import sha256_file
from harpq.mistral_quality import select_windows,DATA_SHA,RECEIPT_SHA
from harpq.read_budget_quality import fresh_starts
from mistral_mixed_inputs import device_settings
from replay_read_limit import ScheduledDense
from run_mistral_pilot import read,save,build
from run_mistral_quality import OriginalWeights


def freeze(a):
    import pyarrow.parquet as pq
    root=a.pilot/'full'
    if sha256_file(root/'receipt.json')!=RECEIPT_SHA or sha256_file(a.data)!=DATA_SHA:
        raise ValueError('wrong source')
    for name,h in read(root/'receipt.json')['tokenizer_sha256'].items():
        if sha256_file(root/name)!=h:raise ValueError('tokenizer mismatch')
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    ids=tok.encode('\n\n'.join(pq.read_table(a.data,columns=['text'])['text'].to_pylist()),
                   add_special_tokens=False,truncation=False)
    old,windows=select_windows(ids)
    if sha256_file(a.previous)!=IDS_SHA or not np.array_equal(np.load(a.previous,allow_pickle=False),windows):
        raise ValueError('failed to reproduce previous validation coordinates')
    starts=fresh_starts(len(ids),old);new=np.array([ids[s:s+65] for s in starts],dtype='<i8')
    if new.shape!=(32,65) or len(set(map(bytes,new)))!=32:raise ValueError('duplicate or incomplete inputs')
    a.out.mkdir(mode=0o700);p=a.out/'ids.npy';np.save(p,new,allow_pickle=False)
    save(a.out/'protocol.json',dict(data=DATA_SHA,receipt=RECEIPT_SHA,old_ids=IDS_SHA,old_starts=old,
                                    starts=starts,count=len(ids),ids=sha256_file(p)))
    print(sha256_file(p),flush=True)


@torch.inference_mode()
def score(a):
    protocol=read(a.inputs/'protocol.json');p=a.inputs/'ids.npy';root=a.pilot/'full'
    if (protocol['ids']!=sha256_file(p) or protocol['receipt']!=sha256_file(root/'receipt.json') or
            protocol['receipt']!=RECEIPT_SHA or protocol['data']!=DATA_SHA or protocol['old_ids']!=IDS_SHA or
            protocol['starts']!=fresh_starts(protocol['count'],protocol['old_starts'])):raise ValueError('changed protocol')
    score_bound_ids(a,p,protocol['ids'])


@torch.inference_mode()
def score_bound_ids(a,p,ids_sha):
    root=a.pilot/'full'
    if sha256_file(p)!=ids_sha or sha256_file(root/'receipt.json')!=RECEIPT_SHA:raise ValueError('wrong inputs')
    ids=torch.from_numpy(np.load(p,allow_pickle=False)).cuda()
    if ids.shape!=(32,65) or ids.dtype!=torch.int64 or ids.min()<0 or ids.max()>=32000:raise ValueError('invalid ids')
    device_settings();a.out.mkdir(mode=0o700)
    with ExitStack() as stack:
        source=OriginalWeights(a.pilot/'assets',stack) if a.mode=='original' else None
        net,state,order=build(root,True,None,a.library,oracle_source=source)
        if a.mode=='adaptive':
            state.dense_spans=[(0,8,2),(8,64,3)]
            for name in order:
                parent,key=name.rsplit('.',1);setattr(net.get_submodule(parent),key,ScheduledDense(name,state))
        else:state.prefix={'original':0,'w4':2,'w6':3}[a.mode]
        result=net(input_ids=ids[:,:-1].contiguous(),use_cache=False)
        y=result.logits
        if (result.past_key_values is not None or state.names!=order or len(order)!=224 or
                y.shape!=(32,64,32000) or y.dtype!=torch.float32 or not y.isfinite().all()):raise ValueError('incomplete oracle')
        nll=torch.nn.functional.cross_entropy(y.flatten(0,1),ids[:,1:].reshape(-1),reduction='none').reshape(32,64)
        for name,t in [('logits',y),('nll',nll)]:np.save(a.out/(name+'.npy'),t.cpu().numpy(),allow_pickle=False)
        save(a.out/'report.json',dict(mode=a.mode,receipt=RECEIPT_SHA,ids=ids_sha,
             device=torch.cuda.get_device_name(),lib=sha256_file(a.library),calls=len(order),
             logits=sha256_file(a.out/'logits.npy'),nll=sha256_file(a.out/'nll.npy')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    f=sub.add_parser('freeze');s=sub.add_parser('score')
    for cmd,keys in [(f,('pilot','data','previous','out')),(s,('pilot','library','inputs','out'))]:
        for k in keys:cmd.add_argument('--'+k,type=Path,required=True)
    s.add_argument('--mode',choices=('original','w4','adaptive','w6'),required=True)
    a=p.parse_args();freeze(a) if a.action=='freeze' else score(a)
