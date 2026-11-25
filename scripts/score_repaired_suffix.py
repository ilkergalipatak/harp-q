"""Use only the frozen train windows to compare fixed old/repaired upper prefixes."""
import argparse
from pathlib import Path
import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from audit_compact_budget import bound,read,require
from harpq.group_balance import CAL_SHA
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.mistral_quality import RECEIPT_SHA
from harpq.oracle_weights import PackedOracleWeights
from harpq.torch_projection import ProjectionSession
from harpq.w4_confirmation import CANDIDATE
from mistral_mixed_inputs import device_settings
from run_mistral_pilot import build,save

FAMILY='6d579de4e98700c512eba2a7fd5fa1a0b95eeb5722d12a44f9c9b38cdcd7bf2f'


def run(a):
    # This entry point stays bound to the historical calibration set.
    return score_bound(a,CAL_SHA,32,(3,4) if a.mode=='old' else (1,2,3,4))


@torch.inference_mode()
def score_bound(a,ids_sha,rows,prefixes):
    device_settings();root=a.pilot/'full';r=read(bound(root/'receipt.json',RECEIPT_SHA))
    family=read(bound(a.family/'family.json',FAMILY))
    require(family['frozen_w4']==CANDIDATE and family['original']==RECEIPT_SHA and
            torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong family or device')
    ids=torch.from_numpy(np.load(bound(a.ids,ids_sha),allow_pickle=False)).cuda()
    require(ids.shape==(rows,65) and ids.dtype==torch.int64 and ids.min()>=0 and ids.max()<32000,'wrong inputs')
    old=a.mode=='old';weights=(root if old else a.family)/'weights'
    manifest=read(bound(weights/'manifest.json',r['manifest_sha256'] if old else family['manifest']))
    shapes={v['id']:tuple(v['original_shape']) for v in manifest['matrices']}
    require(len(shapes)==224 and manifest['packet_count']==47104,'partial checkpoint')
    a.out.mkdir(mode=0o700);native=a.mode=='native';data={}
    from contextlib import ExitStack
    with ExitStack() as stack:
        session=(stack.enter_context(ProjectionSession(a.library,weights,0,0,reuse_stage_source=True,extent_reads=True))
                 if native else None)
        src=None if native else PackedOracleWeights(weights,shapes,checksum=native_checksum(a.library))
        net,st,order=build(root,True,session,a.library,oracle_source=src)
        for p in prefixes:
            row={};st.prefix=p;st.names.clear();st.counts.clear()
            if not native:
                result=net(input_ids=ids[:,:64].contiguous(),use_cache=False);y=result.logits
                require(result.past_key_values is None and st.names==order and y.shape==(rows,64,32000),'bad dense output')
                loss=torch.nn.functional.cross_entropy(y.flatten(0,1),ids[:,1:].reshape(-1),reduction='none')
                np.save(a.out/f'p{p}-nll.npy',loss.reshape(rows,64).cpu().numpy(),allow_pickle=False)
                row['nll']=sha256_file(a.out/f'p{p}-nll.npy')
            else:
                cache=DynamicCache();out=[];steps=[];prev=None
                for sl,positions in [(slice(0,4),4),(slice(4,5),5)]:
                    st.names.clear();st.counts.clear();st.prefill=positions==4
                    res=net(input_ids=ids[:1,sl].contiguous(),past_key_values=cache,use_cache=True)
                    kv=tuple(cache.key_cache)+tuple(cache.value_cache)
                    require(res.past_key_values is cache and len(kv)==64 and st.names==order and len(order)==224
                            and st.counts['chunks']==st.counts['requests']==11776*p and not st.counts.get('fallback_projections',0)
                            and all(t.is_cuda and t.dtype==torch.float32 and t.shape==(1,8,positions,128) for t in kv),
                            'wrong prefix, incomplete projection or KV')
                    if prev is None:prev=tuple(t.clone() for t in kv)
                    else:require(all(torch.equal(t[:,:,:4],q) for t,q in zip(kv,prev,strict=True)),'prior KV changed')
                    steps.append(dict(calls=len(order),io=dict(st.counts),kv_bytes=sum(t.nbytes for t in kv)))
                    out.append(res.logits)
                y=torch.cat(out,dim=1);row.update(steps[0],decode=steps[1])
                require(y.shape==(1,5,32000),'missing native positions')
            require(y.dtype==torch.float32 and y.isfinite().all().item(),'nonfinite or non-FP32 scores')
            f=a.out/f'p{p}-logits.npy';np.save(f,y.cpu().numpy(),allow_pickle=False)
            row.update(calls=len(order),logits=sha256_file(f));data[p]=row
            print(a.mode,2*p,'bit complete',flush=True)
    save(a.out/'report.json',dict(mode=a.mode,source=RECEIPT_SHA,family=FAMILY,ids=ids_sha,torch=torch.__version__,
         library=sha256_file(a.library),device=torch.cuda.get_device_name(),data=data))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('old','repaired','native'))
    for k in ('family','pilot','ids','library','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
