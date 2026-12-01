"""Isolated GPU-0 numerical development gate, no physical-band traffic or timing claim."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from audit_micro_wire import GPU, MAP, MANIFEST, read, require, verify_admission
from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import read_matrix
from harpq.down_generation import PACK
from harpq.mc1_down_bands import development, masks
from harpq.mistral_cell_device import expand
from harpq.mistral_cell_pack import wire_name
from harpq.mistral_cells import decode
from harpq.physical_cohort import PROMPT_DEV
from qgroup_study import write
from score_mistral_cells import Cells, score

OLD = 'e96f087dc17c9152e4719d3904c19f2c66f10016d9d295db63a79a7b9435952d'
IO = 'f9903c4f03b91ba932952faf91f56f9a8b2ab5d6bcab07f582da25f9c6b73d25'


class Half(Cells):
    def apply(self,n,x,levels):
        if n not in self.new:
            return super().apply(n,x,levels)
        require(n not in self.down_seen and len(levels)==1 and x.shape==(64,64,14336))
        d, = levels
        self.down_seen[n]=d
        if not hasattr(self,'down_leaves'):self.down_leaves={}
        require(n not in self.down_leaves and d in (3,4))
        # Independent per-position ranking. CPU sort of GPU FP64 energies is deliberate:
        # this is a quality oracle, not a timing or physical GPU implementation.
        energy=torch.stack([v.double().square().reshape(64,224,64).sum(-1) for v in x]).cpu().numpy()
        require(np.isfinite(energy).all())
        ids=np.argsort(-energy,axis=-1,kind='stable')[...,:112]
        keep=np.zeros(energy.shape,bool)
        np.put_along_axis(keep,ids,True,axis=-1)
        samples=x[[0,63],[0,63]].cpu().numpy()
        expected,_=masks(samples,samples)
        require(np.array_equal(expected,keep[[0,63],[0,63]]) and (keep.sum(-1)==112).all())
        self.down_leaves[n]=dict(depth=d,bands=int(keep.sum()),positions=4096,
            hash=sha256(np.packbits(keep,axis=-1,bitorder='little').tobytes()).hexdigest())
        meta=self.new[n]
        lo=torch.empty((4096,14336),device=x.device,dtype=x.dtype)
        delta=torch.empty_like(lo)
        count=0
        for row,p,cost in read_matrix(self.cellroot,wire_name(n),meta,d,self.crc):
            require(len(p)==d and row==128*count)
            self.read+=cost;count+=1
            low=expand(p[:-1],14336,self.shifts)
            high=expand(p,14336,self.shifts)
            if row==0:
                for w,part in [(high,p),(low,p[:-1])]:
                    require(np.array_equal(w.cpu().numpy(),decode(part,14336)))
            lo[row:row+128]=low
            delta[row:row+128]=high-low
        require(count==32)
        active=torch.from_numpy(keep).to(x.device).repeat_interleave(64,dim=-1)
        linear=torch.nn.functional.linear
        y=linear(x,lo)+linear(x*active,delta)
        for j in (0,63):
            # Direct FP64 hybrid-weight reference for sixteen real output channels.
            a=active[j,j]
            mat=(lo[:16].double()+delta[:16].double()*a)
            ref=mat@x[j,j].double()
            bound=(mat.abs()@x[j,j].double().abs()).clamp_min(1e-6)
            require(bool(torch.all((y[j,j,:16].double()-ref).abs()<=2e-5*bound+1e-7)))
        return {d:y}


def verify_common(v,baseline):
    verify_admission(GPU,v['idle'])
    require(all(v[k]==baseline[k] for k in ('original','panel','gpu','map','pack','role','mode')) and
            (v['original'],v['panel'],v['gpu'],v['map'],v['pack'])==(MANIFEST,PROMPT_DEV,GPU,MAP,PACK)
            and list(v['windows'])==['micro'] and len(v['batches'])==1 and v['batches'][0]['arm']=='micro'
            and v['down_depths']=={'micro':baseline['down_depths']['micro']} and v['batches'][0]['calls']==224
            and v['batches'][0]['dense_file_bytes']==5396496384 and 0<v['peak']<=4<<30 and
            all(dict(s.split() for s in v['events'].splitlines())[k]=='0' for k in ('oom','oom_kill')))
    t=np.asarray(v['target_losses'])
    require(t.shape==(64,64) and np.isfinite(t).all() and t.min()>=0 and v['windows']['micro']==t.mean(1).tolist())
    choices=v['batches'][0]['selections']
    require(set(choices)==set(map(str,range(32))) and all(q['pages']==4096*472 and
            4096<=q['ranges']<=4096*59 and len(bytes.fromhex(q['hash']))==32 for q in choices.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm',choices=('control','half'))
    for n in ('panel','model','packs','crc','maps','cellroot','out','old','storage'):p.add_argument(n,type=Path)
    p.add_argument('--control',type=Path)
    a=p.parse_args()
    prior=read(a.old,OLD)
    physical=read(a.storage,IO)
    require(physical['method']=='O_DIRECT/preadv' and len(physical['layers'])==2)
    # A previous full-leaf replay is mandatory before even opening the candidate.
    reference=prior['windows']['micro']
    old_batch=next(v for v in prior['batches'] if v['arm']=='micro')
    if a.arm=='half':
        require(a.control is not None)
        from harpq.integrity import sha256_file
        cpin=sha256_file(a.control)
        c=read(a.control,cpin);verify_common(c,prior)
        require('down_leaves' not in c and c['windows']['micro']==reference and c['batches']==[old_batch])
    else:require(a.control is None)
    for k,v in dict(mode='cells',role='down',cellpin=PACK,phase_policy='micro',external=None,
            selector_check=None,route_source=None,external_targets=False).items():setattr(a,k,v)
    with wsl.gpu_lock(GPU):score(a,Cells if a.arm=='control' else Half)
    from harpq.integrity import sha256_file
    path=a.out/'result.json';pin=sha256_file(path);v=read(path,pin);verify_common(v,prior)
    if a.arm=='control':
        require(v['windows']['micro']==reference and v['batches']==[old_batch] and 'down_leaves' not in v)
        report=dict(control=pin,reproduced=True)
    else:
        require(c['scope']!=v['scope'] and c['boot']==v['boot'] and
            set(v['down_leaves'])=={f'model.layers.{i}.mlp.down_proj' for i in range(32)})
        for i,d in enumerate(prior['down_depths']['micro']):
            w=v['down_leaves'][f'model.layers.{i}.mlp.down_proj']
            require((w['depth'],w['positions'],w['bands'])==(d,4096,4096*112) and len(bytes.fromhex(w['hash']))==32)
        report=dict(candidate=pin,control=cpin,**development(v['windows']['micro'],reference))
    write(a.out/'verified.json',dict(old=OLD,storage=IO,panel=PROMPT_DEV,**report))
