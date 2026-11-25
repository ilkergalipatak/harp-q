"""Full-model GPU quality replay or four-position JIT spot check of the same W4-only packs."""
import argparse
from pathlib import Path
import numpy as np
import torch

from harpq.integrity import sha256_file
from harpq.group_balance import CAL_SHA
from harpq.mistral_packing import native_checksum
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mistral_spec import names
from harpq.quantization import dequantize_prefix
from harpq.torch_projection import ProjectionSession
from mistral_mixed_inputs import device_settings
from mistral_w4_balance import load_pair,require
from run_mistral_pilot import build,read,save


class MatrixFiles:
    def __init__(self,a,rows):
        self.dir=a.parts;self.library=a.library;self.rows=rows
        self.max_dense_bytes=4*max(v['weights'] for v in rows.values())
        self.crc=native_checksum(a.library)
        for n,row in rows.items():
            require(sha256_file(self.dir/n/'manifest.json')==row['manifest'],'changed candidate manifest')

    def decode(self,name,prefix):
        require(prefix==2,'W4-only study')
        return dequantize_prefix(load_pair(self.dir/name,name,self.crc),2)

    def project_rows(self,name,x,rows,prefix):
        require(prefix==2 and x.shape[0]==4,'expected four prompt positions')
        return self._project(name,x,rows,prefix,True)

    def project(self,name,x,rows,prefix):
        require(prefix==2 and x.ndim==1,'expected a single decode position')
        return self._project(name,x,rows,prefix,False)

    def _project(self,name,x,rows,prefix,multi):
        # One native weight session for just the current projection, closed before the next.
        with ProjectionSession(self.library,self.dir/name,0,0,reuse_stage_source=True) as session:
            op=session.project_rows if multi else session.project
            result=op(name,x,rows,prefix)
            c=result[1]
            require(c['effective']==2 and c['ssd_physical']==self.rows[name]['aligned']
                    and not any(c[k] for k in ('stop','discarded','gpu_hits','ram_hits')),
                    'incomplete native W4 or unexpected cache')
            return result


@torch.inference_mode()
def run(a,*,ids_sha=CAL_SHA,decode=False):
    device_settings()
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090' and
            sha256_file(a.pilot/'full/receipt.json')==RECEIPT_SHA and sha256_file(a.ids)==ids_sha,
            'wrong host, model or frozen windows')
    if a.mode in ('original','w4'):
        from read_budget_quality import score_bound_ids
        return score_bound_ids(a,a.ids,ids_sha)
    if a.mode=='q4_k_m':
        from read_budget_gguf import score_gguf
        require(sha256_file(a.exe)=='e21a6a6f35624a85a7734f4976e0a2beb774262a113ffad292b6c43e7d789c2c',
                'unexpected llama.cpp scoring binary')
        return score_gguf(a,a.ids,ids_sha)
    receipt=a.parts/'receipt.json';require(sha256_file(receipt)==a.receipt_sha,'changed W4 receipt')
    info=read(receipt);rows=info['parts'];require(info['method']=='group-sum-one-move-v1' and
            info['model']==RECEIPT_SHA and rows.keys()==names(True)[0],'incomplete candidate')
    source=MatrixFiles(a,rows);native=a.mode=='native';a.out.mkdir(mode=0o700)
    net,state,order=build(a.pilot/'full',True,source if native else None,a.library,
                          oracle_source=None if native else source)
    ids=torch.from_numpy(np.load(a.ids,allow_pickle=False)).cuda()
    require(ids.shape==(32,65) and ids.dtype==torch.int64,'wrong inputs')
    state.prefix=2;state.prefill=native
    r=net(input_ids=(ids[:1,:4] if native else ids[:,:-1]).contiguous(),use_cache=native)
    y=r.logits
    require(state.names==order and len(order)==224 and y.dtype==torch.float32 and y.isfinite().all().item()
            and y.shape==((1,4,32000) if native else (32,64,32000)), 'incomplete evaluation')
    report=dict(mode=a.mode,receipt=RECEIPT_SHA,candidate=a.receipt_sha,ids=ids_sha,
                calls=len(order),device=torch.cuda.get_device_name(),torch=torch.__version__,lib=sha256_file(a.library))
    if native:
        kv=tuple(r.past_key_values.key_cache)+tuple(r.past_key_values.value_cache)
        require(len(kv)==64 and all(t.is_cuda and t.dtype==torch.float32 and t.shape==(1,8,4,128) for t in kv)
                and state.counts['requests']==2*11776,'missing GPU KV or weight requests')
        report.update(io=dict(state.counts),kv_bytes=sum(t.nbytes for t in kv))
        if decode:
            old=tuple(t.clone() for t in kv)
            state.names.clear();state.counts.clear();state.prefill=False
            nxt=net(input_ids=ids[:1,4:5].contiguous(),past_key_values=r.past_key_values,use_cache=True)
            kv=tuple(nxt.past_key_values.key_cache)+tuple(nxt.past_key_values.value_cache)
            require(nxt.logits.shape==(1,1,32000) and nxt.logits.isfinite().all().item()
                    and nxt.logits.dtype==torch.float32 and state.names==order and state.counts['requests']==23552
                    and all(t.is_cuda and t.dtype==torch.float32 and t.shape==(1,8,5,128)
                    and torch.equal(t[:,:,:4],v) for t,v in zip(kv,old,strict=True)), 'broken single-step CUDA KV or prefix')
            y=torch.cat((y,nxt.logits),dim=1)
            report['decode']=dict(io=dict(state.counts),kv_bytes=sum(t.nbytes for t in kv),calls=len(order))
    else:
        require(r.past_key_values is None,'dense quality must not retain KV')
        loss=torch.nn.functional.cross_entropy(y.flatten(0,1),ids[:,1:].reshape(-1),reduction='none')
        np.save(a.out/'nll.npy',loss.reshape(32,64).cpu().numpy(),allow_pickle=False)
        report['nll']=sha256_file(a.out/'nll.npy')
    np.save(a.out/'logits.npy',y.cpu().numpy(),allow_pickle=False)
    report['logits']=sha256_file(a.out/'logits.npy');save(a.out/'report.json',report)
    print(a.mode,'all 224 Mistral projections validated',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('original','w4','balanced','native','q4_k_m'))
    p.add_argument('--receipt-sha')
    p.add_argument('--exe',type=Path);p.add_argument('--gguf',type=Path)
    for k in ('pilot','parts','library','ids','out'):p.add_argument('--'+k,type=Path,required=k!='parts')
    a=p.parse_args()
    if a.mode in ('balanced','native') and (a.parts is None or not a.receipt_sha):p.error('candidate needs --parts and --receipt-sha')
    if a.mode=='q4_k_m' and (a.exe is None or a.gguf is None):p.error('q4_k_m needs --exe and --gguf')
    run(a)
