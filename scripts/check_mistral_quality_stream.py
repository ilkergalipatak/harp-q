"""Link a prespecified subset of the held-out oracle to the actual selective JIT runtime."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from audit_mistral_quality import IDS_SHA
from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA, compare_stream_rows
from harpq.torch_projection import ProjectionSession
from run_mistral_pilot import build, read, save


def run(root, pilot, library, output):
    ids_path=root/'protocol/ids.npy'
    if sha256_file(ids_path)!=IDS_SHA or sha256_file(pilot/'full/receipt.json')!=RECEIPT_SHA:
        raise ValueError('changed evaluation identity')
    ids=torch.from_numpy(np.load(ids_path,allow_pickle=False)).cuda()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    output.mkdir(mode=0o700)
    results={}
    with torch.inference_mode(), ProjectionSession(library,pilot/'full/weights',256<<20,256<<20,selective_base=True) as session:
        net,state,order=build(pilot/'full',True,session,library)
        for mode,prefix in [('w4',2),('w6',3)]:
            path=root/mode
            gold_path=path/'logits.npy'
            report=read(path/'report.json')
            if (report['mode']!=mode or report['ids_sha256']!=IDS_SHA or report['receipt_sha256']!=RECEIPT_SHA
                    or report['logits_sha256']!=sha256_file(gold_path)):
                raise ValueError('changed dense result')
            out=np.empty((2,4,32000),dtype='f4')
            for ix,window in enumerate((0,7)):
                cache=DynamicCache()
                for t in range(4):
                    state.prefix=prefix;state.names.clear();state.counts.clear()
                    ret=net(input_ids=ids[window:window+1,t:t+1],past_key_values=cache,use_cache=True)
                    cache=ret.past_key_values
                    kv=tuple(cache.key_cache)+tuple(cache.value_cache)
                    if (state.names!=order or len(order)!=224 or len(kv)!=64
                            or state.counts['requests']!=11776*prefix or state.counts['chunks']!=11776*prefix
                            or any(v.shape!=(1,8,t+1,128) or not v.is_cuda or v.dtype!=torch.float32 for v in kv)):
                        raise ValueError('missing projections, prefix or CUDA KV')
                    out[ix,t]=ret.logits.view(-1).cpu().numpy()
            np.save(output/(mode+'.npy'),out,allow_pickle=False)
            error=compare_stream_rows(np.load(gold_path,mmap_mode='r',allow_pickle=False),out)
            results[mode]=dict(max_abs=error, rows=8,logits=out.size,sha256=sha256_file(output/(mode+'.npy')))
            print(mode,'native rows:',8,'max abs',error,flush=True)
    save(output/'report.json',dict(library_sha256=sha256_file(library),ids_sha256=IDS_SHA,results=results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for f in ('root','pilot','library','output'): p.add_argument('--'+f,type=Path,required=True)
    a=p.parse_args();run(a.root,a.pilot,a.library,a.output)
