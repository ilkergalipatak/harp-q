"""One-token two-pass CUDA FFN replay. Only purchased role extents enter the operator."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from audit_ffn_floor import load,read
from budget_scope import cgroup,save,read_bytes
from harpq import mixtral_wsl as wsl
from harpq.channel_bands import LEAF
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.learned_bands import MAPS,decode_map
from harpq.mistral_packing import native_checksum
from harpq.split_purchase import ARMS,open_role,replay_rank
from harpq.subband32 import ARMS as FINE,small_span,verified
from harpq.v4_prefix import BOOK,HEAD,column_body,open_table,open_frame
from harpq.w2_sparse import unpage
from native_w2_first import BANK,SIDE
from qgroup_study import CRC,GPU
from replay_channel_bands import direct,DirectGeometryError,ShortExtentError
from score_learned_bands import dev
from score_v4_bank import decode_column
from v4_device import decode_device


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    sc=read(a.proof/'result.json',a.pin);w=load(a.proof/'witness.npz',sc['witness'],8<<20)
    arm=sc['witness_arm'];fine=a.sub is not None;q,two=(FINE if fine else ARMS)[arm]
    width=32 if fine else 128;groups=14336//width;bank=read(a.bank/'catalog.json',VBANK,2<<20)['layers']
    if fine:
        sub=read(a.sub/'catalog.json',sc['sub_bank'])
        if (sub['bank'],sub['format'])!=(VBANK,'HQVS3201'):raise ValueError('small source')
    maps=read(a.maps/'manifest.json',MAPS)['maps'];side=read(a.side/'manifest.json',SIDE)['matrices']
    raw,cold=direct(a.bank/'table.page',0,4096,4096);book=bytes.fromhex(BOOK)
    if (sc['book'],sc['vbank'],sha256(raw).hexdigest(),sha256_file(a.crc))!=(BOOK,VBANK,BOOK,CRC) or (
            9*q[0]+11*sum(q[1:])!=3220 if fine else sum(q)!=92):
        raise ValueError('wrong source')
    crc=native_checksum(a.crc);cb=dev(open_table(raw).astype('f4'));rows={}
    def rank(v):return v.reshape(groups,width).double().square().sum(-1).argsort(descending=True,stable=True).tolist()
    def expand(body,role,j):
        if not fine:return decode_device(body,128,4096,cb,1) if role=='up' else decode_column(body,cb,j)
        r,c,g=(32,4096,128) if role=='up' else (4096,32,32);n=r*c//g
        z=dev(np.frombuffer(body,'u1'));return (cb[z[2*n:].long()].view(n,g)*z[:2*n].view(torch.float16).float()[:,None]).reshape(r,c)
    for i in range(32):
        cm=bank[str(i)];file=f'L{i:02d}';mp=file+'.coact';key=file+'_'
        if fine:
            index,z=direct(a.sub/(file+'.index'),0,448*128,448*128);cold+=z
            if sha256(index).hexdigest()!=sub['layers'][str(i)][1]:raise ValueError('wrong leaf index')
        raw,z=direct(a.maps/mp,0,32768,32768);cold+=z
        if sha256(raw).hexdigest()!=maps[mp] or maps[mp]!=cm['map']:raise ValueError('map identity')
        perm=dev(decode_map(raw,i).astype('i8'));inv=perm.argsort()
        up=f'model.layers.{i}.mlp.up_proj';down=up.replace('up_proj','down_proj');calls=[]
        def parent(n,role,r,c):
            nonlocal cold
            size=cm[role+'_bytes'];raw,z=direct(a.bank/(n+'.g0'),0,size,size);cold+=z
            if sha256(raw).hexdigest()!=cm[role]:raise ValueError('base identity')
            size=(HEAD.size+36*c+4095)//4096*4096;bs=[];roots=[];ys=[]
            for k in range(r//128):
                f=raw[k*size:(k+1)*size];p=open_frame(f,n,128*k,0,0,book,book,36*c,crc)
                bs.append(p);roots.append(sha256(f).digest());ys.append(decode_device(p,128,c,cb,0))
            return bs,roots,torch.cat(ys)
        _,uh,u=parent(up,'up',14336,4096);db,_,d=parent(down,'down',4096,14336)
        raw,z=direct(a.side/(down+'.top'),0,4096,4096);cold+=z
        if sha256(raw).hexdigest()!=side[down]['top']:raise ValueError('side identity')
        ix,bits=unpage(raw,down,BANK,4096*14336,'top')
        rr=dev(ix.astype('i8')//14336);cc=inv[dev(ix.astype('i8')%14336)];fixed=dev((bits.astype('u4')<<16).view('f4'))
        d[rr,cc]=fixed;x=dev(w[key+'x']);gate=dev(w[key+'gate'])[perm];y=u@x
        ru=rank(gate if two else gate*y);fault_up=a.fault_view and i==0;fault_down=a.fault_view and i==17
        def fetch(k,role,h,par):
            bad=fault_up if role=='up' else fault_down
            origin=a.sub if fine else a.bank;path=(a.fault_view if bad else origin)/(file+('.sub' if fine else '.joint'))
            off,length,total=small_span(k,role,h) if fine else ((4*k+int(role=='down'))*LEAF,h*LEAF,112*4*LEAF)
            before=read_bytes();name=up if role=='up' else down
            try:blob,z=direct(path,off,length,total)
            except (FileNotFoundError,DirectGeometryError,ShortExtentError):
                terms=None;z=read_bytes()-before
            else:
                terms=(verified(blob,index[128*k:128*k+128],name,k,role,h,par,crc) if fine else
                       open_role(blob,cm['pages'][k],name,k,role,h,par,crc))
            calls.append([off,length,z,terms is not None])
            if z!=(0 if bad and a.missing else length) or (terms is None)!=bool(bad):raise ValueError('unexpected admission/charge')
            return terms
        for k in sorted(ru[:q[0]]):
            bs=fetch(k,'up',1,uh[k//4 if fine else k])
            if bs is not None:
                sl=slice(width*k,width*(k+1));y[sl]=(u[sl]+expand(bs[0],'up',1))@x
        rd=rank(gate*y) if two else ru
        ref_rank=w[key+('fault_rd' if fault_up else arm+'_rd')]
        tails=[replay_rank(ru,w[key+arm+'_ru'].tolist(),q[0]),replay_rank(rd,ref_rank.tolist(),q[1])]
        roots={}
        for pos,k in sorted(enumerate(rd[:q[1]]),key=lambda kv:kv[1]):
            h=1+int(pos<q[2])+int(pos<q[3]);coarse=k//4 if fine else k
            if coarse not in roots:roots[coarse]=sha256(b''.join(column_body(p,128,14336,coarse,0) for p in db)).digest()
            par=roots[coarse]
            bs=fetch(k,'down',h,par)
            if bs is not None:
                for j,body in enumerate(bs,1):d[:,width*k:width*(k+1)]+=expand(body,'down',j)
        d[rr,cc]=fixed;out=d@(gate*y)
        refs=[w[key+('fault_up' if fault_up else 'up')],w[key+('fault_down' if fault_up or fault_down else 'down')]]
        errors=[float((z-dev(ref)).double().norm()/dev(ref).double().norm().clamp_min(1e-20)) for z,ref in zip((y[inv],out),refs,strict=True)]
        if max(errors)>=2e-5 or not np.isfinite(errors).all():raise ValueError('physical projections differ')
        rows[str(i)]=dict(calls=calls,ru=ru,rd=rd,errors=errors,unpaid_rank_differences=tails)
    save(a.out/'result.json',dict(arm=arm,proof=a.pin,faults=bool(a.fault_view),missing=a.missing,rows=rows,cold=cold,gpu=GPU,idle=idle,
         scope=cg.name,host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('bank','maps','side','proof','crc','out'):p.add_argument(n,type=Path)
    p.add_argument('pin');p.add_argument('--fault-view',type=Path);p.add_argument('--sub',type=Path);p.add_argument('--missing',action='store_true');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
