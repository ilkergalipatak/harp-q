"""Frozen full Mistral calibration and paired GPU scoring, in separate processes."""
import argparse
from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from harpq import mixtral_wsl as wsl
from harpq.anchor_allocation import allocate,permuted_control,load_table,table_bytes
from harpq.anchor_packets import read_matrix
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.mistral_quality import token_losses
from harpq.mistral_spec import SHARDS
from audit_mistral_anchor import MANIFEST,inventory
from score_mistral_anchor import PacketLinear,attach_model
from screen_mistral_gram import GPU,check,LIB

SEAL='8c0223d1a2e2bd954fca0f45bac214352f32d6ddacd0a158652d626a4bb5e3d6'
CAL='65a0cce941bad73970f0064a783f4d0de787d42fcf3c025faf6a844c8ddbf023'
BUDGET=5475663872


def write(path,value):
    with path.open('x') as f:json.dump(value,f,sort_keys=True,allow_nan=False)


def panel(path,h,n):
    a=np.load(BytesIO(bound_bytes(path,h,65536)),allow_pickle=False)
    check(a.shape==(n,65) and a.dtype==np.int64 and 0<=a.min()<=a.max()<32000,'panel geometry')
    return a


class Fit(PacketLinear):
    def linear(self,n,x,unused):
        rows,cols=self.index[n]['shape']
        original=self.sources[n+'.weight'].get_tensor(n+'.weight').float().cuda()
        y=torch.nn.functional.linear(x,original)
        energy=float(y.double().square().sum())
        errors=torch.zeros(3,dtype=torch.float64,device='cuda')
        for r,bodies,_ in read_matrix(self.root,n,self.index[n],4,self.crc):
            check(len(bodies)==4,'fit requires all candidate depths')
            gold=original[r:r+128]
            for i in range(3):
                e=torch.nn.functional.linear(x,self.expand(bodies[:i+2],cols)-gold)
                errors[i]+=e.double().square().sum()
        check(energy>0,'zero calibration signal')
        self.errors[n]=(errors/energy).tolist()
        return y


class Mapped(PacketLinear):
    def linear(self,n,x,plan):
        return super().linear(n,x,plan[n])


def plan_from(index,errors):
    check(set(errors)==set(index),'incomplete calibration')
    rows={n:([sum(m['size'][:d]) for d in (2,3,4)],errors[n]) for n,m in index.items()}
    value,spent,plan=allocate(rows,BUDGET)
    return dict(depths=plan,objective=value,bytes=spent)


@torch.inference_mode()
def run(a):
    idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    check(sha256_file(a.lib)==LIB,'wrong native checksum library')
    index=json.loads(bound_bytes(a.packs/'manifest.json',MANIFEST,1<<20))['matrices']
    check(inventory(index,'3')['read']==BUDGET,'different budget')
    engine=(Fit if a.mode=='fit' else Mapped)(a.packs,index,native_checksum(a.lib))
    net,state,order,shared,device=attach_model(a.model,index,engine)
    if a.mode=='fit':
        ids=panel(a.cal,CAL,16);engine.errors={};engine.sources={}
        with ExitStack() as stack:
            for name in SHARDS:
                f=stack.enter_context(safe_open(a.model/name,framework='pt',device='cpu'))
                engine.sources.update({k:f for k in f.keys()})
            # Propagate original weights only. No labels, output head or held-out input access.
            net.model(input_ids=torch.from_numpy(ids[:,:-1].copy()).cuda(),use_cache=False)
        check(state.names==order,'calibration did not traverse the full original model')
        chosen=plan_from(index,engine.errors)
        write(a.out,dict(**chosen,errors=engine.errors,cal=CAL,gpu=GPU,idle=idle,manifest=MANIFEST))
        print('frozen plan',sha256_file(a.out),chosen['bytes'],flush=True);return
    seal=json.loads(bound_bytes(a.panels/'seal.json',SEAL,65536))
    record=json.loads(bound_bytes(a.plan,a.plan_sha,1<<20));d=plan_from(index,record['errors'])
    check(all(record[k]==v for k,v in d.items()) and record['cal']==CAL and record['manifest']==MANIFEST,'bad plan')
    chosen=d['depths'];modes=dict(selected=chosen,w6=dict.fromkeys(order,3),
                                  rotated=permuted_control(chosen),w8=dict.fromkeys(order,4))
    a.out.mkdir(mode=0o700)
    for arm,depths in modes.items():
        table=a.out/f'{arm}.bin'; data=table_bytes(depths)
        check(len(data)==224,'physical plan cost')
        with table.open('xb') as f:f.write(data)
        modes[arm]=load_table(order,table.read_bytes())
    for key in ('wiki','play'):
        ids=panel(a.panels/(key+'.npy'),seal[key]['file'],64)
        for arm,p in modes.items():
            state.prefix=p;state.names.clear();engine.read=engine.payload=engine.proof_d2h=0
            output=net(input_ids=torch.from_numpy(ids[:,:-1].copy()).cuda(),use_cache=False)
            check(state.names==order and output.past_key_values is None and output.logits.shape==(64,64,32000),'graph')
            loss=token_losses(output.logits.cpu().numpy(),ids[:,1:]).mean(1);del output
            expect=sum(sum(index[n]['size'][:p[n]]) for n in order)
            check(expect==engine.read and (arm not in ('selected','rotated') or expect==d['bytes']<=BUDGET),'budget')
            write(a.out/f'{key}-{arm}.json',dict(panel=seal[key]['file'],arm=arm,plan=a.plan_sha,
                  manifest=MANIFEST,table=sha256_file(a.out/f'{arm}.bin'),read=expect,
                  h2d=engine.payload,calls=len(order),windows=loss.tolist(),
                  ppl=float(np.exp(loss.mean())),nll=float(loss.mean()),shared=shared,device=device,gpu=GPU,idle=idle))
            print('finished',key,arm,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    for mode,extra in [('fit',['cal']),('score',['panels','plan'])]:
        q=sub.add_parser(mode)
        for k in ['model','packs','lib','out']+extra:q.add_argument(k,type=Path)
        if mode=='score':q.add_argument('plan_sha')
    with wsl.gpu_lock(GPU):run(p.parse_args())
