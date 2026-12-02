"""Physically replay all 32 SwiGLU pairs for one scored token, not a decode timer."""
import argparse
from hashlib import sha256
from pathlib import Path
import mmap,os,stat
import numpy as np
import torch
from audit_ffn_floor import load
from audit_rank_budget import read
from audit_w2_first import BANK
from budget_scope import cgroup,read_bytes,save
from harpq import mixtral_wsl as wsl
from harpq.channel_bands import BANDS,JOINT,LEAF,SCORE,band_part,open_band,pick,split_bundle
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.w2_first import decode,length,size,unwrap
from harpq.w2_sparse import unpage
from harpq.w4_activation import CATALOG
from native_w2_first import SIDE
from qgroup_study import CRC,GPU
from score_w2_first import expand

class DirectGeometryError(ValueError):
    """File exists but does not contain the promised immutable extent."""


class ShortExtentError(IOError):
    """A read of an optional extent did not return its full prefix."""


def direct(p,off,z,total,*,counter=read_bytes,preadv=None):
    if min(z,total)<=0 or min(off,total-off-z)<0 or any(v%4096 for v in (off,z,total)):raise ValueError('unaligned range')
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_DIRECT)
    try:
        st=os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size!=total:raise DirectGeometryError('unexpected direct file')
        with mmap.mmap(-1,z) as buf:
            before=counter()
            if (preadv or os.preadv)(fd,[buf],off)!=z:raise ShortExtentError('short direct read')
            charged=counter()-before
            if charged<z:raise IOError('missing guest charge')
            return buf[:],charged
    finally:os.close(fd)


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    q=read(a.score/'result.json',SCORE);samples=load(a.score/'witness.npz',q['witness'],12<<20)
    b=read(a.bank/'manifest.json',BANK)['matrices'];v=read(a.fit/'manifest.json',CATALOG)['matrices']
    bc=read(a.bands/'catalog.json',BANDS,2<<20);sx=read(a.side/'manifest.json',SIDE)['matrices']
    js=read(a.joint/'catalog.json',JOINT,2<<20)['layers'] if a.joint else {}
    if (bc['format'],bc['source'])!=('HQCB0001',BANK) or sha256_file(a.crc)!=CRC:raise ValueError('wrong immutable source')
    crc=native_checksum(a.crc);logs={};actual={};shifts=torch.tensor([0,2,4,6],device='cuda',dtype=torch.uint8)
    def tensor(x):return torch.from_numpy(np.array(x,copy=True)).cuda()
    for i in range(32):
        key=f'L{i:02d}_';x=tensor(samples[key+'x']);gate=tensor(samples[key+'gate']);selected=None
        calls=[];parent_bytes=child_bytes=side_bytes=0;preloaded={};bundled=[]
        for role in ('up','down'):
            n=f'model.layers.{i}.mlp.{role}_proj';m=b[n];r,c=m['shape'];f0=size(c,'g0')
            raw,g=direct(a.bank/(n+'.g0'),0,m['sizes']['g0'],m['sizes']['g0']);parent_bytes+=g
            if sha256(raw).hexdigest()!=m['sha']['g0']:raise ValueError('base identity')
            w=torch.empty((r,c),device='cuda');parts=[];roots=[]
            for j in range(r//128):
                f=raw[j*f0:(j+1)*f0];part=unwrap(f,n,128*j,c,'g0',bytes(32),crc)
                parts.append(part);roots.append(sha256(f).digest())
                w[128*j:128*(j+1)]=expand([tensor(np.frombuffer(part,'u1'))],'t',c,shifts)
            if role=='up':
                cheap=w@x;selected=pick((gate*cheap).cpu().numpy(),8).tolist()
                if selected!=samples[key+'ids'].tolist():raise ValueError('live selector differs')
                y=cheap.clone();z=size(c,'t1')
                for k in selected:
                    if js:
                        pin,*leaves=js[str(i)][k];blob,g=direct(a.joint/f'L{i:02d}.joint',k*4*LEAF,4*LEAF,112*4*LEAF)
                        if sha256(blob).hexdigest()!=pin:raise ValueError('wrong bundle')
                        preloaded[k]=split_bundle(blob,leaves);raw=preloaded[k][0];bundled.append([k,4*k*LEAF,4*LEAF,pin])
                    else:raw,g=direct(a.fit/'diag'/(n+'.t1'),k*z,z,v[n]['size'])
                    child_bytes+=g;sl=slice(128*k,128*(k+1))
                    p=unwrap(raw,n,128*k,c,'t1',roots[k],crc)
                    y[sl]=tensor(decode([parts[k],p],'t',c))@x
                    calls.append([role,k,1,k*z,z,sha256(raw).hexdigest()])
                actual[key+'up']=y.cpu().numpy();x=gate*y;actual[key+'dx']=x.cpu().numpy()
            else:
                raw,g=direct(a.side/(n+'.top'),0,4096,4096);side_bytes+=g
                if sha256(raw).hexdigest()!=sx[n]['top']:raise ValueError('exact page identity')
                ix,words=unpage(raw,n,BANK,r*c,'top');rr=ix.astype('i8')//c;cc=ix.astype('i8')%c
                value=(words.astype('u4')<<16).view('f4')
                w[tensor(rr),tensor(cc)]=tensor(value)
                for k in selected:
                    per=[[band_part(p,'g0',c,k)] for p in parts];root=sha256(b''.join(v[0] for v in per)).digest()
                    if root.hex()!=bc['matrices'][n]['base'][k]:raise ValueError('wrong selected base')
                    for stage,t in enumerate(('t1','t2','t3'),1):
                        u=length(128,t);bodylen=len(per)*u;z=4096*((120+bodylen+4095)//4096)
                        if js:f=preloaded[k][stage]
                        else:
                            f,g=direct(a.bands/(n+'.'+t),k*z,z,c//128*z);child_bytes+=g
                        body=open_band(f,n,k,stage,root,bodylen,crc);root=sha256(f).digest()
                        if root.hex()!=bc['matrices'][n][t][k]:raise ValueError('wrong selected leaf')
                        for j,ps in enumerate(per):ps.append(body[j*u:(j+1)*u])
                        calls.append([role,k,stage,k*z,z,root.hex()])
                    w[:,k*128:(k+1)*128]=tensor(np.concatenate([decode(ps,'t',128) for ps in per]))
                w[tensor(rr),tensor(cc)]=tensor(value)
                actual[key+'down']=(w@x).cpu().numpy()
        logs[str(i)]=dict(ids=selected,child_calls=calls,parent_guest=parent_bytes,child_guest=child_bytes,side_guest=side_bytes)
        if js:logs[str(i)]['bundle_calls']=bundled
    file=a.out/'outputs.npz'
    with file.open('xb') as f:np.savez_compressed(f,**actual)
    save(a.out/'result.json',dict(score=SCORE,band=BANDS,bank=BANK,fit=CATALOG,side=SIDE,output=sha256_file(file),layers=logs,
        gpu=GPU,idle=idle,scope=cg.name,host_peak=int((cg/'memory.peak').read_text()),gpu_peak=torch.cuda.max_memory_reserved(),
        events=(cg/'memory.events').read_text(),**({'joint':JOINT} if js else {})))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('bank','side','fit','bands','score','crc','out'):p.add_argument(n,type=Path)
    p.add_argument('--joint',type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
