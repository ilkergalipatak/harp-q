"""Untraced single-4090 synchronized decode clocks; no spare GPU, oracle or BF16 FFNs."""
import argparse
from contextlib import ExitStack
import gc
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter_ns

import numpy as np
from safetensors import safe_open
import torch
from transformers import DynamicCache,MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralRotaryEmbedding

from harpq import mixtral_wsl as wsl
from harpq.checkpoint_block import ATTN,checkpoint_calls
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_e6_budget import SLOT,placement
from harpq.mixtral_e6_clock import ORDER
from harpq.mixtral_e6_holdout import WINDOWS,LENGTH
from harpq.mixtral_e6_residual import expert_depths
from harpq.mixtral_e6_replica import FRESH_SEAL,expected_reads
from harpq.mixtral_plan import CONFIG_SHA,FIRST_SHA
from harpq.mixtral_vo import stage
from harpq.torch_projection import ProjectionSession
from mistral_mixed_inputs import device_settings
from mixtral_token29 import GPU,PINS
from mixtral_token29_block0 import packet_block
from prepare_mixtral_block import dump,geometry,require
from run_mixtral_e6_holdout import SEAL,STEPS,attend

CLOCK_SHA='5d918c6f7dbe6fb10d82e1fd1de70ff8cf00abf8c6697e18f64757239513e51c'
BUDGET_SHA='ffc48fa2dbbb81aec3e39863aa745028689ca554f56c5c7a0af066c6c04740f2'


def telemetry():
    return subprocess.check_output([wsl.WINDOWS_SMI,'-i',GPU,
        '--query-gpu=uuid,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used',
        '--format=csv,noheader,nounits'],text=True,timeout=10).strip()


def lane(a,cfg,layout,pins,rotary,emb,ids,arm,mode,reference,*,warm):
    slots=placement(3,mode=='swap'); opened={}
    def factory(layer):
        def create(lib,path,opts):
            key=f'att{layer}' if path.name=='attention' else 'e'+path.name.removeprefix('expert-')
            require((layer==0 or key=='att1') and key not in opened,'foreign/reopened session')
            opened[key]=slots[key]*SLOT
            return ProjectionSession(lib,path,opened[key],0,**opts)
        return create
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    rows=[]; hi,hl=sha256(),sha256(); windows=1 if warm else WINDOWS
    board=telemetry()
    with ExitStack() as stack:
        (b0,a0,e0),(b1,a1,e1)=[stack.enter_context(packet_block(cfg,layout,root,pins[i],a.lib,arm,
                retain_layer=True,cache_factory=factory(i))) for i,root in enumerate((a.base_package,a.packs/'1'))]
        gate=b1.block_sparse_moe.moe.gate; e0.matrix_prefixes=expert_depths(True)
        def bytecount(): return sum(owner.counts['ssd_physical'] for owner in (a0,e0,a1))
        for j in range(windows):
            c0,c1=DynamicCache(),DynamicCache()
            for pos,n in (STEPS[:5] if warm else STEPS):
                for owner in (a0,a1):
                    owner.matrix_prefixes={k:stage(k,3 if not pos else int(arm[-1])) for k in ATTN}
                x=emb[j:j+1,pos:pos+n].contiguous(); before=bytecount()
                torch.cuda.synchronize()
                start=perf_counter_ns()
                z=attend(b0,rotary,x,c0,pos); h=b0.post_attention_layernorm(z)
                m,l0=b0.block_sparse_moe(h)
                r=attend(b1,rotary,z+m,c1,pos)
                normalized=b1.post_attention_layernorm(r)
                l1=gate(normalized.reshape(-1,normalized.shape[-1]))
                ids1=l1.float().softmax(-1).topk(2).indices
                torch.cuda.synchronize()
                elapsed=perf_counter_ns()-start
                routes=l0.float().softmax(-1).topk(2).indices.tolist()
                require(a0.names+e0.names==[k for k,_ in checkpoint_calls(routes)] and
                        a1.names==list(ATTN) and not e1.names and not any(e1.session.opens),'dispatch mismatch')
                for owner in (a0,a1,e0): owner.names.clear()
                hi.update(h.cpu().contiguous().numpy().tobytes()); hl.update(l1.cpu().contiguous().numpy().tobytes())
                rows.append(dict(window=j,pos=pos,token=int(ids[j,pos]),ns=elapsed,
                                 read=bytecount()-before,route=ids1[-1].tolist()))
                if a.replica: rows[-1]['q0']=routes  # outside the clock, including all six prefill routes
        counts={k:dict(owner.counts) for k,owner in [('attention0',a0),('attention1',a1),('experts0',e0)]}
    if not warm:
        if a.replica:
            require(expected_reads([r['q0'] for r in rows],mode)==[r['read'] for r in rows],
                    'actual per-step direct reads disagree with the packet plan')
        else:
            require((hi.hexdigest(),hl.hexdigest(),counts)==(reference['inputs'],reference['logits'],reference['counts']),
                    'clock path diverged from verified numerical or I/O reference')
        require(sum(opened.values())==5120*SLOT and set(opened)==set(slots),'changed total VRAM reservation')
    return dict(rows=rows,inputs=hi.hexdigest(),logits=hl.hexdigest(),counts=counts,
                opened=opened,before=board,after=telemetry())


@torch.inference_mode()
def run(a):
    idle=wsl.check_idle(GPU); wsl.verify_cuda_mask(GPU); device_settings()
    require(torch.cuda.device_count()==1 and torch.__version__=='2.7.1+cu126' and
            sha256_file(a.lib)==CLOCK_SHA and CLOCK_SHA!=wsl.TRACE_SHA and
            re.search(r'^TracerPid:\s+0$',Path('/proc/self/status').read_text(),re.M),'invalid timing runtime')
    previous=json.loads(bound_bytes(a.reference/'result.json',BUDGET_SHA,1<<20))
    require(previous['gpu']==GPU and previous['panel']==SEAL and previous['plan']['donor']==3,'wrong archive')
    panel=FRESH_SEAL if a.replica else SEAL
    seal=json.loads(bound_bytes(a.panel/'seal.json',panel,65536))
    ids=np.load(BytesIO(bound_bytes(a.panel/'ids.npy',seal['ids'],1<<20)),allow_pickle=False)
    require(ids.shape==(WINDOWS,LENGTH) and ids.dtype==np.int64,'input shape mismatch')
    cd=json.loads(bound_bytes(a.meta/'config.json',CONFIG_SHA,65536)); layout=geometry(cd)
    cfg=MixtralConfig.from_dict(cd); cfg._attn_implementation='eager'
    rotary=MixtralRotaryEmbedding(cfg,device='cuda')
    pins=json.loads(bound_bytes(a.packs/'pins.json',PINS,65536))
    require(sha256_file(a.first)==FIRST_SHA,'embedding source')
    with safe_open(a.first,framework='pt',device='cpu') as f:
        tab=f.get_slice('model.embed_tokens.weight')
        emb=torch.stack([torch.cat([tab[int(i):int(i)+1] for i in row]) for row in ids]).float().cuda()
    a.out.mkdir(mode=0o700); files=[]; checks={}
    for rep,order in enumerate(ORDER):
        for arm,mode in order:
            args=(a,cfg,layout,pins,rotary,emb,ids,arm,mode,previous['arms'][arm][mode])
            lane(*args,warm=True)
            print('start',rep,arm,mode,flush=True)
            result=lane(*args,warm=False)
            if a.replica:
                signature=(result['inputs'],result['logits'],[(r['route'],r['q0']) for r in result['rows']])
                require(signature==checks.setdefault(arm,signature),'placement/repeat changed fresh-panel numerics')
            name=f'{rep}-{arm}-{mode}.json'
            dump(a.out/name,result); files.append([name,sha256_file(a.out/name)])
            print('verified',name,flush=True)
    dump(a.out/'result.json',dict(gpu=GPU,library=CLOCK_SHA,prior=BUDGET_SHA,panel=panel,idle=idle,
         clock='perf_counter_ns+cuda_device_synchronize',warmup='fresh separate cache: 6 prefill + 4 decode',
         script=sha256_file(Path(__file__)),files=files))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('lib','reference','panel','meta','first','packs','base-package','out'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--replica',action='store_true',help='pinned independent panel; verify direct reads and paired logit identity')
    with wsl.gpu_lock(GPU): run(p.parse_args())
