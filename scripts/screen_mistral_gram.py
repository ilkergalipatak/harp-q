"""Holdout projection screen, not a full-model or latency benchmark. Offline WSL only."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from harpq import mixtral_wsl as wsl
from harpq.chunk_container import write_chunked_container
from harpq.dense_gram import gram_pair, screen_gate
from harpq.group_balance import balanced_w4
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import quantize_aligned, native_checksum
from harpq.mistral_spec import SHARDS
from harpq.torch_projection import ProjectionSession

GPU = 'GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'
LIB = '5d918c6f7dbe6fb10d82e1fd1de70ff8cf00abf8c6697e18f64757239513e51c'
PANEL = ('8b24d039a9a6a473d0a0fc17f9111ea337e32d21525ba2d1d49357f38667fa95',
         'e2cc815e74dba3c5a2e4182827e15721830e06da1ead7d4e7f5e50efcc09c859')


def check(ok,why):
    if not ok: raise ValueError(why)


@torch.inference_mode()
def screen(a):
    for f,(n,h) in SHARDS.items():
        path=a.model/f
        check(path.stat().st_size==n and sha256_file(path)==h,'checkpoint identity: '+f)
    check(sha256_file(a.lib)==LIB,'wrong native library')
    ids=[np.load(BytesIO(bound_bytes(p,h,65536)),allow_pickle=False)
         for p,h in zip((a.first_panel,a.second_panel),PANEL,strict=True)]
    check([t.shape for t in ids]==[(64,65),(24,38)] and
          all(t.dtype==np.int64 and t.min()>=0 and t.max()<32000 for t in ids),'token panels')
    excluded=np.unique(np.concatenate([t.ravel() for t in ids]))
    pool=np.setdiff1d(np.arange(3,32000,dtype='i8'),excluded)
    train=np.random.default_rng(620298).choice(pool,4096,replace=False)
    check(not np.intersect1d(train,excluded).size,'overlapping calibration')
    idle=wsl.check_idle(GPU); wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    a.out.mkdir(mode=0o700)
    crc=native_checksum(a.lib); results={}
    with safe_open(a.model/next(iter(SHARDS)),framework='pt',device='cpu') as f:
        table=f.get_tensor('model.embed_tokens.weight')
        norm=f.get_tensor('model.layers.0.input_layernorm.weight').float().cuda()
        check(table.shape==(32000,4096) and norm.shape==(4096,),'wrong geometry')
        def embed(ix):
            x=table[torch.from_numpy(ix)].float().cuda()
            return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)*norm
        xc=embed(train).reshape(-1,32,128).transpose(0,1).double()
        gram=(xc.transpose(1,2)@xc/len(train)).cpu().numpy()
        gram+=.02*np.diagonal(gram,axis1=1,axis2=2).mean(1)[:,None,None]*np.eye(128)
        panels=[embed(t) for t in ids]
        for tag,rows in [('q_proj',4096),('k_proj',1024),('v_proj',1024)]:
            name='model.layers.0.self_attn.'+tag
            wt=f.get_tensor(name+'.weight')
            check(wt.shape==(rows,4096),'wrong projection shape')
            w=wt.float().numpy()
            ctrl,_=balanced_w4(w,quantize_aligned(wt))
            cand=gram_pair(w,ctrl,gram)
            check(cand.stages[0] is ctrl.stages[0] and
                  np.array_equal(cand.stages[1].scales,ctrl.stages[1].scales),'prefix change')
            gold=[x@wt.float().cuda().T for x in panels]
            rec={}
            for key,pair in [('control',ctrl),('candidate',cand)]:
                loc=a.out/(tag+'-'+key)
                manifest=write_chunked_container(loc,{name:pair},checksum=crc)
                sizes={item.name:item.stat().st_size for item in loc.iterdir() if item.is_file()}
                deq=torch.from_numpy(pair.dequantize(2)).cuda()
                errors=[((x@deq.T)-g).double().square().mean((1,2)).cpu().tolist()
                        for x,g in zip(panels,gold,strict=True)]
                witness={}
                with ProjectionSession(a.lib,loc,0,0) as session:
                    vec=panels[0][0,0].clone().contiguous()
                    for depth in (1,2):
                        y,s=session.project(name,vec,rows,depth)
                        oracle=torch.from_numpy(pair.dequantize(depth)).cuda()@vec
                        torch.testing.assert_close(y,oracle,rtol=2e-4,atol=2e-4)
                        check(s['effective']==depth and s['ssd_physical']>0 and s['weight_h2d']>0
                              and not s['activation_h2d'] and not s['activation_d2h'],'not streamed')
                        witness[depth]=dict(max_abs=float((y-oracle).abs().max()),stats=s)
                rec[key]=dict(window_mse=errors,sizes=sizes,manifest=sha256_file(loc/'manifest.json'),
                              packets=manifest['packet_count'],witness=witness)
            check(rec['control']['sizes']==rec['candidate']['sizes'],'serialized size changed')
            for depth in (1,2):
                cs,ts=[rec[k]['witness'][depth]['stats'] for k in ('control','candidate')]
                check(all(cs[k]==ts[k] for k in ('chunks','ssd_physical','weight_h2d')),'traffic changed')
            results[tag]=rec
            print('verified '+tag,flush=True)
    gates=[]
    for panel in range(2):
        gates.append(screen_gate(*[[r[k]['window_mse'][panel] for r in results.values()]
                                   for k in ('control','candidate')]))
    report=dict(gpu=GPU,idle=idle,library=LIB,shards=SHARDS,panels=PANEL,torch=torch.__version__,
                token_ids_sha=hashlib.sha256(train.astype('<i8').tobytes()).hexdigest(),
                matrices=results,gates=gates,passed=all(g['passed'] for g in gates))
    with (a.out/'result.json').open('x') as f:
        json.dump(report,f,sort_keys=True,allow_nan=False)
    print('screen',report['passed'],gates,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('model','first_panel','second_panel','lib','out'):
        parser.add_argument(k,type=Path)
    with wsl.gpu_lock(GPU): screen(parser.parse_args())
