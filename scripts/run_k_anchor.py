"""Real GGUF-derived progressive panels; an uncapped GPU quality experiment only."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.k_anchor import WIDTH
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.mistral_quality import token_losses
from k_anchor_device import Engine
from prepare_k_anchor import ROLES
from run_anchor_allocation import panel,write
from score_mistral_anchor import anchor_skeleton,MistralRotaryEmbedding
from score_llama_control import GGUF
from screen_mistral_gram import GPU,LIB

PANELS={'wiki':'e2e87f8eefc8c29309d9a1b3bc22b6d2c0cdcaf0e5b54ab3bb0bd29d4629fd9c',
        'play':'73ac61db44d42adf8750f02e39b2d24a65290bcad0ddd514846bbb00f38f4b35'}
MANIFEST='046f0355f5fc84ffbdc0cc7ce8c21fa39d60f7fa8471034b618390a62046432b'


def attach_k_model(root,manifest,e,packed_aux=None):
    index=manifest['index']
    net,state,order,shared,cfg=anchor_skeleton({n:index[key] for n,key in e.mapping.items()},e)
    attached=set()
    def assign(n,t):
        parent,k=n.rsplit('.',1);setattr(net.get_submodule(parent),k,torch.nn.Parameter(t,requires_grad=False))
        attached.add(n)
    for n,h in manifest['norms'].items():
        raw=bound_bytes(root/n,h,16384)
        dest=('model.norm.weight' if n=='output_norm.weight' else 'model.layers.'+n.split('.')[1]+'.'+
              ('input_layernorm' if '.attn_norm.' in n else 'post_attention_layernorm')+'.weight')
        assign(dest,torch.from_numpy(np.frombuffer(raw,'<f4').copy()).cuda())
    for n,k in [('token_embd.weight','model.embed_tokens.weight'),('output.weight','lm_head.weight')]:
        kind=index[n]['kind'];depth=len(WIDTH[kind])
        if packed_aux is None:assign(k,e.matrix(n,depth))
        else:
            mod=packed_aux(kind,index[n]['shape'],e.planes(n,depth),n=='token_embd.weight')
            parent,leaf=k[:-len('.weight')].rsplit('.',1) if '.' in k[:-len('.weight')] else ('',k.split('.')[0])
            setattr(net.get_submodule(parent) if parent else net,leaf,mod);attached.add(k)
    if attached!=shared:raise ValueError('shared weights incomplete')
    net.model.rotary_emb=MistralRotaryEmbedding(cfg,device='cuda');net.eval()
    return net,state,order


def decode_full(a,net,e,state,order,proof,aux):
    from transformers.cache_utils import DynamicCache
    from audit_anchor_wire import CAL
    from harpq.anchor_decode_check import check_scores
    gate=json.loads(bound_bytes(a.gate,a.gate_sha,65536))
    if (gate['manifest']!=MANIFEST or not gate['eligible_for_fresh_quality']['full'] or
        gate['certificate']!=a.cert_sha):raise ValueError('full development quality not admitted')
    ids=panel(a.panels/'cal.npy',CAL,16)[0].tolist()
    for history in ('own','common'):
        cache=DynamicCache();sent=ids[:16];tokens=[];hits=[];prefix=sent.copy();steps=[]
        for j in range(4):
            def forward(seq,live):
                e.reset();state.names.clear();state.prefix='full'
                y=net(input_ids=torch.tensor([seq],device='cuda'),use_cache=live,
                      past_key_values=cache if live else None)
                if state.names!=order or (y.past_key_values is not (cache if live else None)):
                    raise ValueError('incorrect real decoder graph or cache')
                bill=[sum(t[i] for t in e.traffic) for i in (2,3)]
                if bill!=[4187357184,4185391104]:raise ValueError('unmatched projection traffic')
                return y.logits[0,-1].cpu().numpy(),bill
            live,bill=forward(sent,True)
            kv=tuple(cache.key_cache)+tuple(cache.value_cache)
            if len(kv)!=64 or not all(t.is_cuda and t.shape==(1,8,16+j,128) for t in kv):
                raise ValueError('incorrect per-layer GPU KV')
            oracle,repeat_bill=forward(prefix,False)
            q=check_scores(live[None],oracle[None])
            token=int(live.argmax());tokens.append(token);hits.append(sent[-1])
            p=a.out/f'{history}-{j}.npy'
            with p.open('xb') as f:np.save(f,np.stack([live,oracle]),allow_pickle=False)
            steps.append(dict(parity=q,bill=bill,replay_bill=repeat_bill,kv=sum(t.nbytes for t in kv),
                              raw=sha256_file(p)))
            nxt=token if history=='own' else ids[16+j]
            if nxt==2:break
            sent=[nxt];prefix.append(nxt)
        write(a.out/(history+'.json'),dict(**proof,certificate=a.cert_sha,admission=a.gate_sha,cal=CAL,
              history=history,tokens=tokens,last_inputs=hits,steps=steps,aux=aux))
        print('emitted',history,tokens,flush=True)


@torch.inference_mode()
def run(a):
    if (a.parent not in a.root.parents or sha256_file(a.lib)!=LIB or
        not any(l.split()[4]==str(a.parent) and ' - tmpfs ' in l
                for l in Path('/proc/self/mountinfo').read_text().splitlines()) or
        any(p.exists() for p in a.hidden)):raise ValueError('original sources not isolated')
    wsl.verify_cuda_mask(GPU);idle=wsl.check_idle(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    manifest=json.loads(bound_bytes(a.root/'manifest.json',MANIFEST,1<<20))
    if manifest['source']!=GGUF or manifest['format']!='HQKA0001':raise ValueError('wrong source')
    index=manifest['index']
    mapping={f'model.layers.{i}.{v}':f'blk.{i}.{k}.weight' for i in range(32) for k,v in ROLES.items()}
    e=Engine(a.root,index,mapping,native_checksum(a.lib))
    a.out.mkdir(mode=0o700)
    proof=dict(gpu=GPU,idle=idle,source=GGUF,manifest=MANIFEST,hidden=list(map(str,a.hidden)),mode=a.mode)
    if a.mode=='certify':
        for j,(n,m) in enumerate(sorted(index.items()),1):
            for d in range(1,len(WIDTH[m['kind']])+1):
                e.matrix(n,d,True)
            if j%32==0:print('GPU checked',j,flush=True)
        write(a.out/'result.json',dict(**proof,hashes=e.witness,traffic=e.traffic))
        print('certified',len(e.witness),flush=True);return
    cert=json.loads(bound_bytes(a.cert,a.cert_sha,1<<20))
    if (cert['manifest']!=MANIFEST or cert['mode']!='certify' or
        cert['hashes']!={f'{n}/{i}':h for n,m in index.items() for i,h in enumerate(m['float32'],1)}):
        raise ValueError('missing GPU FP32 certification')
    net,state,order=attach_k_model(a.root,manifest,e)
    aux=e.traffic.copy()
    if a.mode=='decode':
        return decode_full(a,net,e,state,order,proof,aux)
    for cohort,h in PANELS.items():
        ids=panel(a.panels/(cohort+'.npy'),h,64)
        x=torch.from_numpy(ids[:,:-1].copy()).cuda();labels=torch.from_numpy(ids[:,1:].copy()).cuda()
        for arm in ('full','short'):
            e.reset();state.prefix=arm;state.names.clear()
            y=net(input_ids=x,use_cache=False)
            if state.names!=order or y.past_key_values is not None or y.logits.shape!=(64,64,32000):
                raise ValueError('incorrect complete forward')
            device=[]
            for j in range(0,64,4):
                z=y.logits[j:j+4].double()
                device.extend((torch.logsumexp(z,-1)-z.gather(-1,labels[j:j+4,:,None]).squeeze(-1)).mean(1).tolist())
            losses=token_losses(y.logits.cpu().numpy(),ids[:,1:]).mean(1);del y,z
            if np.max(np.abs(losses-device))>1e-11:raise ValueError('CPU and GPU label losses differ')
            write(a.out/f'{cohort}-{arm}.json',dict(**proof,panel=h,arm=arm,certificate=a.cert_sha,
                  calls=state.names.copy(),traffic=e.traffic,aux=aux,windows=losses.tolist(),ce=device))
            print('completed',cohort,arm,float(losses.mean()),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['certify','score','decode'])
    for k in ('root','lib','out','panels','parent'):p.add_argument(k,type=Path)
    p.add_argument('hidden',nargs=3,type=Path)
    p.add_argument('--cert',type=Path);p.add_argument('--cert-sha')
    p.add_argument('--gate',type=Path);p.add_argument('--gate-sha')
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
