"""Freeze the two separate splits and verify the selection without reading test losses."""
import argparse
from pathlib import Path
import numpy as np

from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mistral_mixed import TEST_SHA, TRAIN_SHA, frozen_windows, choose_blocks, stage_costs
from run_mistral_pilot import read,save


def freeze(pilot, train, test, output):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    root=pilot/'full'
    if sha256_file(root/'receipt.json')!=RECEIPT_SHA: raise ValueError('wrong model')
    receipt=read(root/'receipt.json')
    for n,h in receipt['tokenizer_sha256'].items():
        if sha256_file(root/n)!=h: raise ValueError('wrong tokenizer')
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    info={}; output.mkdir(mode=0o700); seen=set()
    for label,f,h,count in [('train',train,TRAIN_SHA,16),('test',test,TEST_SHA,32)]:
        if sha256_file(f)!=h: raise ValueError('wrong split')
        text='\n\n'.join(pq.read_table(f,columns=['text']).column('text').to_pylist())
        ids=tok.encode(text,add_special_tokens=False,truncation=False)
        starts,w=frozen_windows(ids,count)
        unique={row.tobytes() for row in w}
        if len(unique)!=count or unique & seen: raise ValueError('duplicate selected window')
        seen.update(unique)
        path=output/(label+'.npy');np.save(path,w,allow_pickle=False)
        info[label]=dict(ids_sha256=sha256_file(path),data_sha256=h,starts=starts,corpus_tokens=len(ids))
    save(output/'protocol.json',dict(receipt_sha256=RECEIPT_SHA,splits=info))


def load_ids(root,split):
    entry=read(root/'protocol.json')
    f=root/(split+'.npy'); d=entry['splits'][split]
    if (entry['receipt_sha256']!=RECEIPT_SHA or d['data_sha256']!={'train':TRAIN_SHA,'test':TEST_SHA}[split]
            or sha256_file(f)!=d['ids_sha256']): raise ValueError('changed input protocol')
    a=np.load(f,allow_pickle=False)
    if a.shape!=({'train':16,'test':32}[split],129) or a.dtype!=np.int64 or a.min()<0 or a.max()>=32000:
        raise ValueError('bad Mistral windows')
    return a


def device_settings():
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def policies(root,pilot):
    plan=read(root/'plan.json'); receipt=pilot/'full/receipt.json'; catalog=pilot/'full/weights/manifest.json'
    if (sha256_file(receipt)!=RECEIPT_SHA or plan['receipt_sha256']!=RECEIPT_SHA
           or sha256_file(catalog)!=read(receipt)['manifest_sha256']
           or plan['protocol_sha256']!=sha256_file(root/'inputs/protocol.json')):
        raise ValueError('plan is not bound to sources')
    cost=stage_costs(read(catalog)['matrices'])[0]
    modes={'w4':[],'w6':list(range(32)),'stride8':list(range(0,32,4)),'stride16':list(range(0,32,2))}
    for k in (8,16): modes['cal'+str(k)]=choose_blocks(plan['w4']['local'],plan['w6']['local'],k)
    if modes!=plan['blocks'] or tuple(plan['stage_cost_per_block'])!=cost: raise ValueError('changed plan')
    return modes,cost


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('pilot','train','test','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();freeze(a.pilot,a.train,a.test,a.output)
