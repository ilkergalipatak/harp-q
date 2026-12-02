"""Physical V4 FFN replay on a sealed calibration position, not an end-to-end decode clock."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from audit_ffn_floor import load,read
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.leaf_ladder import leaf_span
from harpq.learned_bands import MAPS,decode_map
from harpq.mistral_packing import native_checksum
from harpq.v4_prefix import BOOK,HEAD,column_body,open_frame,open_table,purchased
from harpq.w2_sparse import unpage
from native_w2_first import BANK,SIDE
from qgroup_study import CRC,GPU
from replay_channel_bands import DirectGeometryError,ShortExtentError,direct
from score_learned_bands import dev
from score_v4_bank import decode_column
from v4_device import decode_device


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    sc=read(a.score/'result.json',a.score_pin);w=load(a.score/'witness.npz',sc['witness'],8<<20)
    b=read(a.bank/'catalog.json',sc['vbank'],2<<20);maps=read(a.maps/'manifest.json',MAPS)['maps']
    raw,z=direct(a.bank/'table.page',0,4096,4096);book=bytes.fromhex(BOOK)
    if (sha256(raw).hexdigest(),sc['book'],b['book'],sc['maps'],sha256_file(a.lib))!=(BOOK,BOOK,BOOK,MAPS,CRC):raise ValueError('replay identity')
    cb=dev(open_table(raw).astype('f4'));crc=native_checksum(a.lib);sx=read(a.side/'manifest.json',SIDE)['matrices']
    rows={};cold=z
    for i in range(32):
        cm=b['layers'][str(i)];n=f'L{i:02d}.coact';raw,z=direct(a.maps/n,0,32768,32768);cold+=z
        if sha256(raw).hexdigest()!=maps[n] or maps[n]!=cm['map']:raise ValueError('map')
        p=dev(decode_map(raw,i).astype('i8'));inv=p.argsort();u=f'model.layers.{i}.mlp.up_proj';d=u.replace('up_proj','down_proj')
        def parent(n,role,r,c):
            nonlocal cold
            length=cm[role+'_bytes'];raw,z=direct(a.bank/(n+'.g0'),0,length,length);cold+=z
            if sha256(raw).hexdigest()!=cm[role]:raise ValueError('G0 identity')
            size=(HEAD.size+36*c+4095)//4096*4096;parts=[];hs=[];ys=[]
            for j in range(r//128):
                f=raw[j*size:(j+1)*size];part=open_frame(f,n,128*j,0,0,book,book,36*c,crc)
                hs.append(sha256(f).digest());parts.append(part);ys.append(decode_device(part,128,c,cb,0))
            return parts,hs,torch.cat(ys)
        _,uh,up=parent(u,'up',14336,4096);db,_,down=parent(d,'down',4096,14336)
        key=f'L{i:02d}_';x=dev(w[key+'x']);gate=dev(w[key+'gate'])[p];y=up@x
        ids=(gate*y).reshape(112,128).double().square().sum(-1).argsort(descending=True,stable=True)[:30].tolist()
        if ids!=w[key+'rank'][0,16].tolist():raise ValueError('independent physical rank')
        raw,z=direct(a.side/(d+'.top'),0,4096,4096);cold+=z
        if sha256(raw).hexdigest()!=sx[d]['top']:raise ValueError('exact side')
        ix,bits=unpage(raw,d,BANK,4096*14336,'top')
        rr=dev(ix.astype('i8')//14336);cc=inv[dev(ix.astype('i8')%14336)]
        exact=dev((bits.astype('u4')<<16).view('f4'));down[rr,cc]=exact
        fault=a.faults and i in (0,17)
        if fault:refy=(up@x)[inv];refd=down@(gate*y)
        else:refy=dev(w[key+'up']);refd=dev(w[key+'down'])
        calls=[];admitted=[]
        for slot,k in sorted(enumerate(ids),key=lambda v:v[1]):
            h=4 if slot<2 else 3;span=leaf_span(k,h)
            try:blob,z=direct(a.bank/f'L{i:02d}.joint',*span)
            except FileNotFoundError:calls.append([k,h,0,'missing']);continue
            except (DirectGeometryError,ShortExtentError):calls.append([k,h,0,'incomplete']);continue
            root=sha256(b''.join(column_body(v,128,14336,k,0) for v in db)).digest()
            bs=purchased(blob,cm['pages'][k],u,d,k,h,book,uh[k],root,crc)
            calls.append([k,h,z,'invalid' if bs is None else 'ok'])
            if bs is None:continue
            sl=slice(128*k,128*k+128);y[sl]=(up[sl]+decode_device(bs[0],128,4096,cb,1))@x
            for j,v in enumerate(bs[1:],1):down[:,sl]+=decode_column(v,cb,j)
            admitted.append(k)
        down[rr,cc]=exact;out=down@(gate*y)
        def rel(x,y):return float((x-y).double().norm()/y.double().norm().clamp_min(1e-20))
        errs=[rel(y[inv],refy),rel(out,refd)]
        expected='missing' if fault and i==0 else 'invalid' if fault else 'ok'
        if (len(admitted)!=(0 if fault else 30) or any(v[-1]!=expected for v in calls) or
                any(not 0<=e<2e-5 for e in errs)):raise ValueError(f'bad purchased projection {i}: {errs}')
        rows[str(i)]=dict(ids=ids,calls=calls,errors=errs)
        print('direct V4 layer',i,flush=True)
    save(a.out/'result.json',dict(rows=rows,cold=cold,faults=a.faults,score=a.score_pin,vbank=sc['vbank'],
         gpu=GPU,idle=idle,scope=cg.name,events=(cg/'memory.events').read_text(),host_peak=int((cg/'memory.peak').read_text())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('bank','maps','side','score','lib','out'):p.add_argument(k,type=Path)
    p.add_argument('score_pin');p.add_argument('--faults',action='store_true');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
