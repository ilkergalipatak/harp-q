"""Full-model training-fit test: ordinary, identical table arithmetic, or corrected omissions."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear
from budget_scope import cgroup
from harpq import qlang,qswap,qpredict,qleaf,qgroup,mixtral_wsl as wsl
from harpq.down_fallback import fields,geometry,gate,unwire,wire,reconstruct
from harpq.down_generation import PACK
from harpq.lazy_experts import bound_bytes
from harpq.mistral_mixed import TRAIN_SHA
from harpq.mlp_leaf_trade import separate,DEV_SEAL
from harpq.physical_cohort import PROMPT_DEV
from qgroup_study import GPU,write
from score_mlp_leaf_trade import Trade,read,forward


def panel(a):
    r=read(a.fit,qlang.SEAL)['panels']['fit']
    if (r['file'],r['source'],len(r['starts']))!=(qlang.PINS['fit'],TRAIN_SHA,32):raise ValueError('fit seal')
    for p,seal,pin in [(a.qgroup,qgroup.SEAL,qgroup.PINS),(a.qswap,qswap.SEAL,qswap.PINS),
                       (a.qleaf,qleaf.SEAL,qleaf.PINS),(a.qpredict,qpredict.PANEL_SEAL,qpredict.PINS)]:
        v=read(p,seal)['panels']['fit']
        if (v['file'],v['source'],len(v['starts']))!=(pin['fit'],TRAIN_SHA,32):raise ValueError('wrong exclusion')
        separate(r['starts'],v['starts'])
    v=read(a.dev,DEV_SEAL)
    if (v['panel'],v['source'],len(v['starts']))!=(PROMPT_DEV,TRAIN_SHA,64):raise ValueError('dev seal')
    separate(r['starts'],v['starts'])
    ids=np.load(BytesIO(bound_bytes(a.panel,r['file'],65536)),allow_pickle=False)
    if ids.shape!=(32,65) or ids.dtype!=np.int64 or ids.min()<0 or ids.max()>=32000:raise ValueError('fit IDs')
    return ids


def corrected_engine(tables,identity):
    class Fallback(Trade):
        def __init__(self,*args):
            super().__init__(*args);self.correction=None;self.rows={};self.checked={}
            self.tab={d:torch.from_numpy(t.astype('f4')).cuda() for d,t in tables.items()}

        def observe_parent(self,n,row,parts,low):
            if row==0:
                if self.correction is not None or n in self.rows:raise ValueError('parent out of order')
                self.correction=low.new_empty((4096,14336));self.rows[n]=0
            if self.rows[n]!=row:raise ValueError('stripe out of order')
            d=len(parts);raw=[torch.from_numpy(np.frombuffer(b,'u1').copy()).cuda() for b in parts]
            def digits(b):return ((b[:,None]>>self.shifts)&3).reshape(-1,128)
            b=raw[0];sg=digits(b[28672:]);idx=(sg&1)*4+digits(raw[1])
            if d==3:idx=idx*4+digits(raw[2])
            v=self.tab[d][idx.long()]
            val=(torch.where(sg>=2,-v,v)*b[:28672].view(torch.float16).float()[:,None]).reshape(128,14336)
            if row in (0,3968):
                ref=reconstruct(*fields(parts,14336),tables[d])
                if not np.array_equal(val.cpu().numpy(),ref):raise ValueError('parent-only CPU/GPU mismatch')
            self.correction[row:row+128]=val-low;self.rows[n]+=128

        def down_output(self,n,x,mask,lo,delta):
            base=super().down_output(n,x,mask,lo,delta)
            c=self.correction;self.correction=None
            changed=int(torch.count_nonzero(c))
            if self.rows[n]!=4096 or (changed==0)!=identity:raise ValueError('wrong intervention')
            y=base+linear(x*(~mask),c)
            if identity and not torch.equal(y,base):raise ValueError('identity arithmetic mismatch')
            for b,t in ((0,63),(31,0)):
                m=mask[b,t];z=x[b,t].double()
                mat=lo[:16].double()+torch.where(m,delta[:16],c[:16]).double()
                if not torch.all((y[b,t,:16].double()-mat@z).abs()<=2e-5*(mat.abs()@z.abs())+1e-7):
                    raise ValueError('selected-upper/omitted-parent projection mismatch')
            self.checked[n]=changed
            return y
    return Fallback


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    weights=read(a.weights,a.record);rows={int(i):r for i,r in weights['layers'].items()}
    if not gate(rows)[0] or not weights['advance'] or weights['mc1']!=PACK or weights['table']!=a.pin:
        raise ValueError('weight gate failed')
    learned=bound_bytes(a.table,a.pin,4096);unwire(learned)
    control=wire({d:geometry(d)[0] for d in (2,3)})
    eff=learned if a.mode=='learned' else control
    ids=panel(a);a.arm='center'
    factory=Trade if a.mode=='ordinary' else corrected_engine(unwire(eff),a.mode=='identity')
    v,e=forward(a,ids,cg,idle,factory)
    checks=getattr(e,'checked',{})
    if len(checks)!=(0 if a.mode=='ordinary' else 32):raise ValueError('incomplete checks')
    write(a.out/'result.json',dict(**v,mode=a.mode,panel=qlang.PINS['fit'],fit=qlang.SEAL,
        table=a.pin,weights=a.record,effective=None if a.mode=='ordinary' else sha256(eff).hexdigest(),
        table_charge=0 if a.mode=='ordinary' else 4096,changes=checks))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('ordinary','identity','learned'))
    for n in ('panel','fit','qgroup','qswap','qleaf','qpredict','dev','model','packs','crc','maps','mc1','table','weights','out'):
        p.add_argument(n,type=Path)
    p.add_argument('pin');p.add_argument('record');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
