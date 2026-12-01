"""Independent layer-major Mistral reference. Never used for serving or clocks."""
import argparse
import json
from io import BytesIO
from pathlib import Path
import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from anchor_device import attach_shared
from audit_micro_wire import GPU,MAP,MANIFEST,require
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import decode_stripe,read_matrix
from harpq.down_generation import PACK,DOWNS,checked_down
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_cell_pack import wire_name
from harpq.mistral_cells import decode as decode_mc1
from harpq.mistral_gate_history import FIT,apply_catalog,catalog,spans
from harpq.mistral_gate_scale import GATES
from harpq.mistral_transfer import model_ids
from harpq.mistral_packing import native_checksum
from harpq.physical_cohort import PROMPT_DEV
from harpq.qlang import depth,layout
from qgroup_study import CRC,write
from qlayer_model import BandEngine


class Expanded(BandEngine):
    def apply(self,n,x,levels):
        return {d:torch.nn.functional.linear(x,self.layer_weights[n,d]) for d in levels}


def materialize(e,n,meta,root,stages):
    rows,cols=meta['shape'];mc=n in DOWNS
    for d in stages:e.layer_weights[n,d]=torch.empty((rows,cols),device='cuda',dtype=torch.float32)
    for row,parts,_ in read_matrix(root,wire_name(n) if mc else n,meta,max(stages),e.crc):
        require(len(parts)==max(stages))
        for d in stages:
            # Host decoder and ordinary FP32 GEMM: neither fused kernel nor direct reader is reused.
            w=(decode_mc1 if mc else decode_stripe)(parts[:d],cols)
            e.layer_weights[n,d][row:row+128].copy_(torch.from_numpy(w))


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if a.screen_inputs:
        ids=model_ids(a.panel,a.screen_inputs);need_rows=range(64)
    else:
        ids=np.load(BytesIO(bound_bytes(a.panel,PROMPT_DEV,65536)),allow_pickle=False)
        require(ids.shape==(64,65) and ids.dtype==np.int64);need_rows=(0,63)
    require(sha256_file(a.crc)==CRC)
    idx=json.loads(bound_bytes(a.packs/'manifest.json',MANIFEST,1<<20))['matrices']
    down=checked_down(idx,json.loads(bound_bytes(a.down/'manifest.json',PACK,65536))['matrices'])
    fit=a.arm=='fit'
    require(fit==bool(a.fit))
    mats=apply_catalog(idx,catalog(a.fit/'manifest.json',MANIFEST)) if fit else idx
    e=Expanded(a.packs,idx,native_checksum(a.crc));e.depths={};e.sizes=[472]*32;e.capture={}
    with np.load(BytesIO(bound_bytes(a.maps,MAP,2<<20)),allow_pickle=False) as z:
        for i,(p,s) in enumerate(zip(z['p'],z['s'],strict=True)):
            layout(p,s,14336,924);e.maps[i]=(p,s)
    net,state,order,_,_=attach_shared(a.shared,idx,e)
    layers=list(net.model.layers);norm=net.model.norm
    hidden={j:net.model.embed_tokens(torch.from_numpy(ids[j:j+1,:64].copy()).cuda()) for j in need_rows}
    ranks={j:np.empty((64,32,472),'<u2') for j in need_rows};kv=[]
    net.model.config.num_hidden_layers=1;net.model.norm=torch.nn.Identity()
    state.prefix='micro'
    for i,layer in enumerate(layers):
        e.layer_weights={};family=order[7*i:7*(i+1)];require(len(family)==7)
        for n in family:
            require(n.startswith(f'model.layers.{i}.'))
            ds=(2,3) if n.endswith('.up_proj') else (4 if n in DOWNS and i in (1,24,29,30) else depth(n,'full'),)
            root=a.down if n in DOWNS else a.fit if n in GATES and fit else a.packs
            materialize(e,n,down[n] if n in DOWNS else mats[n],root,ds)
        # A single genuine decoder layer with its own cache traverses the same
        # 16+1+... schedule; subsequent layers consume its outputs in original order.
        net.model.layers=torch.nn.ModuleList([layer]);layer.self_attn.layer_idx=0
        for j in need_rows:
            cache=DynamicCache();parts=[]
            for lo,hi in spans():
                state.names.clear();e.capture.clear()
                res=net.model(inputs_embeds=hidden[j][:,lo:hi],past_key_values=cache,use_cache=True)
                require(res.past_key_values is cache and state.names==family and e.gate is None and set(e.capture)=={i})
                require(all(len(arr)==1 and arr[0].is_cuda and arr[0].shape==(1,8,hi,128)
                            for arr in (cache.key_cache,cache.value_cache)))
                ranks[j][lo:hi,i]=e.capture[i][0]
                parts.append(res.last_hidden_state)
            hidden[j]=torch.cat(parts,dim=1);kv.append([i,j,int(cache.get_seq_length())])
        del e.layer_weights
        print('completed reference layer',i,flush=True)
    archives={}
    for j in need_rows:
        # Preserve the same prefill/decode widths for the final normalization and head.
        x=torch.cat([net.lm_head(norm(hidden[j][:,lo:hi])) for lo,hi in spans()],dim=1)[0].cpu().numpy()
        require(x.shape==(64,32000) and np.isfinite(x).all())
        file=a.out/f'r{j:02}.npz'
        with file.open('xb') as f:np.savez_compressed(f,logits=x,choices=ranks[j])
        archives[str(j)]=sha256_file(file)
    write(a.out/'result.json',dict(gpu=GPU,idle=idle,arm=a.arm,pack=FIT if fit else MANIFEST,mc1=PACK,panel=a.screen_inputs or PROMPT_DEV,
          map=MAP,kv=kv,archives=archives,scope=cg.name,host_peak=int((cg/'memory.peak').read_text())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('arm',choices=('control','fit'))
    for k in ('panel','packs','down','shared','maps','crc','out'):p.add_argument(k,type=Path)
    p.add_argument('--fit',type=Path)
    p.add_argument('--screen-inputs',metavar='SHA256',help='64 documents, 64 inputs each; no final labels')
    with wsl.gpu_lock(GPU):run(p.parse_args())
