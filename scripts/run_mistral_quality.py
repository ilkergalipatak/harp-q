"""Held-out teacher-forced representation check, separate from native streaming/timing."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from harpq.integrity import sha256_file
from harpq.mistral_quality import DATA_SHA, RECEIPT_SHA, select_windows
from harpq.mistral_spec import SHARDS, names
from prepare_mistral_pilot import checked_git_blob
from run_mistral_pilot import build, read, save


def freeze(pilot, data, output):
    import pyarrow.parquet as pq
    if sha256_file(data)!=DATA_SHA or sha256_file(pilot/'full/receipt.json')!=RECEIPT_SHA:
        raise ValueError('wrong data or model')
    receipt=read(pilot/'full/receipt.json')
    for name,h in receipt['tokenizer_sha256'].items():
        if sha256_file(pilot/'full'/name)!=h: raise ValueError('changed tokenizer')
    rows=pq.read_table(data,columns=['text']).column('text').to_pylist()
    text='\n\n'.join(rows)
    tokenizer=AutoTokenizer.from_pretrained(pilot/'full',local_files_only=True)
    ids=tokenizer.encode(text,add_special_tokens=False,truncation=False)
    starts,windows=select_windows(ids)
    output.mkdir(mode=0o700)
    np.save(output/'ids.npy',windows,allow_pickle=False)
    save(output/'protocol.json',dict(data_sha256=DATA_SHA,receipt_sha256=RECEIPT_SHA,
         starts=starts, corpus_tokens=len(ids), ids_sha256=sha256_file(output/'ids.npy')))


class OriginalWeights:
    """Original projection values, promoted to FP32 one matrix at a time, no requantization."""
    def __init__(self, assets, stack):
        self.mapping=json.loads(checked_git_blob(assets/'model.safetensors.index.json',
                              '1d76bd3b4dd491998e6f67d1a7b181623ebbf7f9'))['weight_map']
        self.files={}
        for filename,(size,h) in SHARDS.items():
            path=assets/filename
            if path.stat().st_size!=size or sha256_file(path)!=h: raise ValueError('changed original shard')
            self.files[filename]=stack.enter_context(safe_open(path,framework='pt',device='cpu'))
        self.shapes={n: self.files[self.mapping[n+'.weight']].get_slice(n+'.weight').get_shape()
                     for n in names(True)[0]}
        self.max_dense_bytes=max(int(np.prod(s))*4 for s in self.shapes.values())
        self.dtypes=set()

    def decode(self,name,prefix):
        if prefix!=0: raise ValueError('original oracle does not take a quantized prefix')
        key=name+'.weight'
        w=self.files[self.mapping[key]].get_tensor(key)
        if w.dtype not in (torch.bfloat16,torch.float16) or list(w.shape)!=self.shapes[name]:
            raise ValueError('unexpected original weight')
        self.dtypes.add(str(w.dtype))
        return w.float().numpy()


def evaluate(pilot, lib, protocol, output, mode):
    frozen=read(protocol/'protocol.json')
    if (frozen['data_sha256']!=DATA_SHA or frozen['receipt_sha256']!=RECEIPT_SHA
            or sha256_file(pilot/'full/receipt.json')!=RECEIPT_SHA
            or sha256_file(protocol/'ids.npy')!=frozen['ids_sha256']):
        raise ValueError('wrong protocol')
    windows=np.load(protocol/'ids.npy',allow_pickle=False)
    if windows.shape!=(8,129) or windows.min()<0 or windows.max()>=32000:
        raise ValueError('wrong window shape or vocabulary')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    output.mkdir(mode=0o700)
    with ExitStack() as stack, torch.inference_mode():
        source=OriginalWeights(pilot/'assets',stack) if mode=='original' else None
        net,state,order=build(pilot/'full',True,None,lib,oracle_source=source)
        state.prefix={'original':0,'w4':2,'w6':3}[mode]
        ids=torch.from_numpy(windows).cuda()
        logits=net(input_ids=ids[:,:-1].contiguous(), use_cache=False, return_dict=True).logits
        if (state.names!=order or len(order)!=224 or logits.shape!=(8,128,32000)
                or logits.dtype!=torch.float32 or not logits.isfinite().all().item()):
            raise ValueError('invalid representation forward')
        nll=torch.nn.functional.cross_entropy(logits.flatten(0,1),ids[:,1:].reshape(-1),
                                              reduction='none').reshape(8,128)
        np.save(output/'nll.npy',nll.cpu().numpy(),allow_pickle=False)
        np.save(output/'logits.npy',logits.cpu().numpy(),allow_pickle=False)
        save(output/'report.json',dict(mode=mode,receipt_sha256=RECEIPT_SHA,ids_sha256=frozen['ids_sha256'],
             calls=len(order),source_dtypes=sorted(source.dtypes) if source else [],
             logits_sha256=sha256_file(output/'logits.npy'),nll_sha256=sha256_file(output/'nll.npy'),
             device=torch.cuda.get_device_name(),torch_version=torch.__version__,cuda=torch.version.cuda))
        print(mode,'1024 held-out targets',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    f=sub.add_parser('freeze'); e=sub.add_parser('evaluate')
    for cmd,fields in [(f,('pilot','data','output')),(e,('pilot','library','protocol','output'))]:
        for field in fields: cmd.add_argument('--'+field,type=Path,required=True)
    e.add_argument('--mode',choices=['original','w4','w6'],required=True);a=p.parse_args()
    if a.action=='freeze': freeze(a.pilot,a.data,a.output)
    else: evaluate(a.pilot,a.library,a.protocol,a.output,a.mode)
