"""GPU counterfactual sweep on train only; ordinary single-policy engine for witnesses and gate."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from harpq import mixtral_wsl as wsl
from harpq.anchor_block_signal import apply_grouped, best_pair, depth_groups, pair_plan, single
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.mistral_quality import token_losses
from audit_mistral_anchor import MANIFEST
from run_anchor_allocation import Mapped,BUDGET,write,panel
from score_mistral_anchor import PacketLinear,attach_model
from screen_mistral_gram import GPU,LIB,check

SEAL='620ce6ca811c5e10b82d919f9fa9d2f40f765868f89e58fe69b6f070230e0fc1'
ARMS={'w6':single(),**{f'b{k}-{2*d}':single(k,d) for k in range(32) for d in (2,4)}}


class Grouped(PacketLinear):
    def linear(self,n,x,plans):
        def project(v,d):return PacketLinear.linear(self,n,v,d)
        return apply_grouped(x,plans,int(n.split('.')[2]),project,torch.cat)


def bill(index,plans):
    byte=payload=0
    for n,m in index.items():
        r,c=m['shape']
        for d in depth_groups(plans,int(n.split('.')[2])):
            byte+=sum(m['size'][:d]);payload+=r*c//64+d*r*c//4
    return [byte,payload]


@torch.inference_mode()
def run(a):
    idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    check(sha256_file(a.lib)==LIB,'wrong CRC library')
    index=json.loads(bound_bytes(a.packs/'manifest.json',MANIFEST,1<<20))['matrices']
    seal=json.loads(bound_bytes(a.panels/'seal.json',SEAL,65536))['panels']
    baseline=bill(index,[single()]);check(baseline[0]==BUDGET,'baseline bill')
    delta=np.array([np.subtract(bill(index,[single(k,4)]),baseline) for k in range(32)])
    check(np.all(delta>0) and np.all(delta==delta[0]) and all(
        np.array_equal(np.subtract(baseline,bill(index,[single(k,2)])),delta[0]) for k in range(32)),
        'block stages differ in physical cost')
    a.out.mkdir(mode=0o700)
    cls=Grouped if a.mode=='sweep' else Mapped
    engine=cls(a.packs,index,native_checksum(a.lib))
    net,state,order,_,_=attach_model(a.model,index,engine)
    def evaluate(split,arms,grouped=False):
        size=32 if split=='fit' else 64
        ids=panel(a.panels/(split+'.npy'),seal[split]['ids'],size)
        names=list(arms);plans=list(arms.values());expected=bill(index,plans)
        x=torch.from_numpy(ids[:,:-1].copy()).cuda()
        state.names.clear();engine.read=engine.payload=engine.proof_d2h=0
        if grouped:
            state.prefix=plans
            y=net.model(input_ids=x.repeat(len(plans),1),use_cache=False)
            check(y.last_hidden_state.shape==(len(plans)*size,64,4096),'hidden geometry')
            def logits(i):return net.lm_head(y.last_hidden_state[i*size:(i+1)*size])
        else:
            check(len(plans)==1,'single-policy witness')
            state.prefix={n:plans[0][int(n.split('.')[2])] for n in index}
            y=net(input_ids=x,use_cache=False)
            def logits(i):return y.logits
        check(state.names==order and y.past_key_values is None and
              [engine.read,engine.payload]==expected,'unmatched graph/bill')
        windows={}
        for i,key in enumerate(names):
            z=logits(i).cpu().numpy();check(z.shape==(size,64,32000),'logit geometry')
            windows[key]=token_losses(z,ids[:,1:]).mean(1).tolist();del z
        row=dict(windows=windows,file=engine.read,h2d=engine.payload,ids=seal[split]['ids'],
                 plans=arms,calls=len(order),gpu=GPU,manifest=MANIFEST)
        return row
    if a.mode=='sweep':
        rows={}; sources=[]
        for i in range(0,len(ARMS),8):
            names=list(ARMS)[i:i+8];r=evaluate('fit',{k:ARMS[k] for k in names},True)
            p=a.out/f'group-{i:02d}.json';write(p,r);sources.append(sha256_file(p))
            rows.update(r['windows']);print('fit finished',i,len(names),flush=True)
        d,u,v=best_pair(rows['w6'],[rows[f'b{k}-4'] for k in range(32)],[rows[f'b{k}-8'] for k in range(32)])
        p=a.out/'chosen.json';write(p,dict(donor=d,receiver=u,predicted=v,sources=sources,
              seal=SEAL,manifest=MANIFEST,stage=delta[0].tolist(),idle=idle,gpu=GPU))
        print('locked',sha256_file(p),flush=True);return
    # This process is launched only after the choice file exists and its digest is recorded.
    chosen=json.loads(bound_bytes(a.sweep/'chosen.json',a.chosen_sha,65536))
    check(chosen['seal']==SEAL and chosen['manifest']==MANIFEST,'wrong search')
    d,u=chosen['donor'],chosen['receiver'];candidate=pair_plan(d,u)
    rows={}
    for i,h in zip(range(0,65,8),chosen['sources'],strict=True):
        rows.update(json.loads(bound_bytes(a.sweep/f'group-{i:02d}.json',h,1<<20))['windows'])
    check(len(rows)==65 and best_pair(rows['w6'],[rows[f'b{k}-4'] for k in range(32)],
          [rows[f'b{k}-8'] for k in range(32)])==(d,u,chosen['predicted']),'bad frozen selection')
    for k in ('w6','b0-4','b31-8'):
        r=evaluate('fit',{k:ARMS[k]});diff=max(abs(np.array(r['windows'][k])-rows[k]))
        check(diff<=.0001,'group/ordinary loss mismatch')
        write(a.out/f'fit-{k}.json',dict(**r,max_diff=diff));print('witness',k,diff,flush=True)
    for split,k,p in [('fit','chosen',candidate),('gate','w6',single()),('gate','chosen',candidate),
                      ('gate','rotated',pair_plan((d+13)%32,(u+13)%32))]:
        r=evaluate(split,{k:p});check([r['file'],r['h2d']]==baseline,'unequal deployed bills')
        write(a.out/f'{split}-{k}.json',dict(**r,choice=a.chosen_sha))
        print('ordinary',split,k,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    for mode in ('sweep','verify'):
        q=sub.add_parser(mode)
        for k in ['model','packs','lib','panels','out']+(['sweep'] if mode=='verify' else []):
            q.add_argument(k,type=Path)
        if mode=='verify':q.add_argument('chosen_sha')
    with wsl.gpu_lock(GPU):run(p.parse_args())
