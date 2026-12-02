"""Blind weight-only preflight: no token inputs, no unquantized model at runtime."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
from audit_ffn_floor import read
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import MAPS,decode_map
from harpq.mistral_spec import SHARDS
from harpq.v4_prefix import BOOK,open_table,decode_body,tile_coords
from harpq.w2_sparse import unpage
from harpq.w2_trellis import books,decode,path
from native_w2_first import BANK,SIDE
from preflight_v4 import original
from qgroup_study import GPU
from score_learned_bands import dev
from v4_device import encode_device
from w2_trellis_device import encode


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    table=open_table(bound_bytes(a.table,BOOK,4096));codes=books(table);cb=dev(codes);records={}
    maps=read(a.maps/'manifest.json',MAPS)['maps'];sides=read(a.side/'manifest.json',SIDE)['matrices']
    def verify(val,ix,out):
        # CPU dynamic program over every group, including all final-scale transitions.
        if not np.array_equal(path(val.cpu().numpy(),ix.cpu().numpy()),out.cpu().numpy()):raise ValueError('assignment mismatch')
    with ExitStack() as st:
        by=original(st,a.model)
        for i in range(32):
            name=f'L{i:02d}.coact';perm=decode_map(bound_bytes(a.maps/name,maps[name],32768),i).astype('i8')
            for role,r,c,end in [('up',14336,4096,2),('down',4096,14336,4)]:
                n=f'model.layers.{i}.mlp.{role}_proj';key=n+'.weight';w=by[key].get_tensor(key).cuda().float()
                w=w.index_select(0 if role=='up' else 1,dev(perm));rows=[]
                if role=='down':
                    ix,_=unpage(bound_bytes(a.side/(n+'.top'),sides[n]['top'],4096),n,BANK,r*c,'top')
                    rr=ix//c;cc=np.argsort(perm)[ix%c]
                for j,k in tile_coords(i,r//128,c//128):
                    x=w[j*128:j*128+128,k*128:k*128+128].contiguous();gold=x.cpu().numpy().astype('f8')
                    row=dict(tile=[j,k],bytes=[],stock=[],trellis=[])
                    for mode in ('stock','trellis'):
                        acc=torch.zeros_like(x);replay=np.zeros(x.shape,'f4')
                        for h in range(end):
                            if h==0 and mode=='trellis':
                                raw,term=encode(x-acc,cb,witness=verify);ind=decode(raw,128,128,codes)
                            else:
                                raw,term=encode_device(x-acc,cb[0],h);ind=decode_body(raw,128,128,table,h)
                            if len(raw)!=(4608 if h==0 else 4352):raise ValueError('different rate')
                            if mode=='stock':row['bytes'].append(len(raw))
                            acc+=term;replay+=ind
                            if not np.array_equal(acc.cpu().numpy(),replay):raise ValueError('different decoded prefix')
                            err=gold-replay
                            if role=='down':
                                m=(rr//128==j)&(cc//128==k);err[rr[m]%128,cc[m]%128]=0
                            row[mode].append(float(np.square(err).sum()))
                    rows.append(row)
                records[n]=rows;del w
            print('trellis sample layer',i,flush=True)
    save(a.out/'result.json',dict(codec='two-state-w2-v1',book=BOOK,maps=MAPS,side=SIDE,records=records,
          shards={k:v[1] for k,v in SHARDS.items()},gpu=GPU,idle=idle,scope=cg.name,
          host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('model','maps','side','table','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
