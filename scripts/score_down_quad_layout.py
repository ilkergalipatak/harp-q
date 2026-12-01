"""Fit or score one frozen optional-tail layout; no qleaf or external token input."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
import torch
from budget_scope import cgroup
from harpq import qgroup,qleaf,qswap,qpredict,mixtral_wsl as wsl
from harpq.anchor_packets import read_matrix
from harpq.down_quad_layout import fit,order,repack
from harpq.lazy_experts import bound_bytes
from harpq.mistral_cell_pack import wire_name
from harpq.mistral_mixed import TRAIN_SHA
from harpq.mlp_leaf_trade import DEV_SEAL,separate
from harpq.physical_cohort import PROMPT_DEV
from qgroup_study import GPU,write
from score_mlp_leaf_trade import Trade,read,forward

OLD='4ff9385bfdd0b2b668fae655588642378a6ea8b7acfa0a5fd7fa3dae07e02ed1'
SIZE=32*112*4


def panel(a):
    seals=[(a.qgroup,qgroup.SEAL,qgroup.PINS),(a.predict,qpredict.PANEL_SEAL,qpredict.PINS),
           (a.qleaf,qleaf.SEAL,qleaf.PINS),(a.qswap,qswap.SEAL,qswap.PINS)]
    rows=[]
    for path,seal,pins in seals:
        r=read(path,seal)['panels']['fit']
        if (r['source'],r['file'],len(r['starts']))!=(TRAIN_SHA,pins['fit'],32):raise ValueError('bad fit')
        rows.append(r['starts'])
    d=read(a.dev,DEV_SEAL)
    if (d['source'],d['panel'],len(d['starts']))!=(TRAIN_SHA,PROMPT_DEV,64):raise ValueError('bad exclusion')
    rows.append(d['starts'])
    for i in (0,1):
        for j in range(i+1,len(rows)):separate(rows[i],rows[j])
    h=(qgroup if a.mode=='fit' else qpredict).PINS['fit']
    ids=np.load(BytesIO(bound_bytes(a.panel,h,65536)),allow_pickle=False)
    if ids.shape!=(32,65) or ids.dtype!=np.int64 or ids.min()<0 or ids.max()>=32000:raise ValueError('fit IDs')
    return h,ids


def loadmap(blob):
    if len(blob)!=16384 or any(blob[SIZE:]):raise ValueError('invalid map file')
    m=np.frombuffer(blob[:SIZE],'<u4').reshape(32,112)
    for row in m:order(row)
    return m


def witness(e,mask):
    """All 4096 layer-0 rows, authenticated complete parent/optional files.

    Reorder actual two-bit bytes. Independently expand their four digits
    and check every channel's physical destination, plus the inverse.
    """
    n='model.layers.0.mlp.down_proj';p=order(mask);num=0;h=sha256()
    shifts=np.array([0,2,4,6],dtype='u1')
    def digits(b):return ((b[:,:,None]>>shifts)&3).reshape(128,14336)
    for row,parts,_ in read_matrix(e.pack,wire_name(n),e.down[n],3,e.crc):
        if row!=num*128 or len(parts)!=3:raise ValueError('not a complete W6 tail')
        orig=np.frombuffer(parts[-1],'u1').reshape(128,-1);wire=repack(orig,mask)
        if (not np.array_equal(digits(wire),digits(orig)[:,p]) or
            not np.array_equal(repack(wire,mask,inverse=True),orig)):raise ValueError('physical byte mismatch')
        h.update(wire.tobytes());num+=1
    if num!=32:raise ValueError('incomplete witness')
    return dict(rows=4096,bytes=4096*14336//4,wire_sha=h.hexdigest())


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    h,ids=panel(a);training=a.mode=='fit';built={}
    if training:
        if a.table or a.pin or not a.previous:raise ValueError('unexpected input')
        orig=read(a.previous,OLD);maps=None
    else:
        if a.previous or not a.table or not a.pin:raise ValueError('missing frozen table')
        maps=loadmap(bound_bytes(a.table,a.pin,16384))
        if a.mode=='identity':maps=np.full_like(maps,0xffff)
    class Quad(Trade):
        def mask(self,i,key,x,k):
            if training and key=='down':
                if i in built or k!=112:raise ValueError('duplicate down')
                # Labels and downstream weights do not enter the layout.
                energy=x.double().reshape(32,64,112,32,4).square().sum((0,1,4))
                built[i]=fit(energy.cpu().numpy())
            return super().mask(i,key,x,k)
        def physical_order(self,i,key):
            if key=='down' and not training:return order(maps[i])
            return super().physical_order(i,key)
    a.arm='center';v,e=forward(a,ids,cg,idle,Quad)
    if training:
        if (set(built)!=set(range(32)) or any(v[k]!=orig[k] for k in
                ('target_losses','routes','calls','map','original','mc1','model_stage_bytes'))):
            raise ValueError('qgroup fit donor differs')
        m=np.stack([built[i] for i in range(32)]).astype('<u4')
        blob=m.tobytes()+bytes(16384-SIZE);maps=loadmap(blob)
        if not np.array_equal(m,maps):raise ValueError('round-trip')
        with (a.out/'layout.u32').open('xb') as f:f.write(blob)
        pin=sha256(blob).hexdigest()
    else:pin=a.pin
    effective=maps.tobytes()+bytes(16384-SIZE)
    write(a.out/'result.json',dict(**v,panel=h,mode=a.mode,trains_on=qgroup.PINS['fit'],
          table=pin,effective=sha256(effective).hexdigest(),resident_bytes=len(effective),
          witness=witness(e,maps[0]) if training else None,fit_control=OLD))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('fit','identity','trained'))
    for n in ('panel','qgroup','predict','qleaf','qswap','dev','model','packs','crc','maps','mc1','out'):
        p.add_argument(n,type=Path)
    p.add_argument('--table',type=Path);p.add_argument('--pin');p.add_argument('--previous',type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
