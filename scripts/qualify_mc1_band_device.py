"""Separate full-frame FP64 oracle, restricted direct-read worker, and receipt replay."""
import argparse
import ctypes as ct
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from budget_scope import cgroup
from harpq.anchor_packets import read_matrix
from harpq.anchor_residency import sizes
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mc1_band_device import leaf_wire
from harpq.mc1_band_file import fetch
from harpq.mc1_down_bands import masks, replacement
from harpq.mistral_cell_pack import wire_name
from harpq.mistral_cell_reader import CellReader
from harpq.mistral_cells import decode
from marian_encoder_stage import checksum
from probe_mc1_band_file import RAW
from screen_mc1_down_bands import CAP, PACK, captures, read, require

IO='f9903c4f03b91ba932952faf91f56f9a8b2ab5d6bcab07f582da25f9c6b73d25'
HOST='cc606cc8f3734ee831b033b187aeee966ed9b3baf74c1d43ae9f356f0f596bea'
CUDA='da5bba3bb252f042a06c27b23fdb2303fac3a9a37118b5cd383a3a9aa0512902'
GPU='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'
NAMES=[f'model.layers.{i}.mlp.down_proj' for i in (0,1)]
ROWS=[0,127,128,4095]
CASES=[(j,k) for j in range(24) for k in ('dynamic','fixed')]+[(0,'missing'),(12,'missing')]


def save(path,arr):
    with path.open('xb') as f:np.save(f,arr,allow_pickle=False)
    return sha256_file(path)


def array(path,pin,shape,dtype):
    d=np.dtype(dtype)
    v=np.load(BytesIO(bound_bytes(path,pin,int(np.prod(shape))*d.itemsize+256)),allow_pickle=False)
    require(v.shape==shape and v.dtype==d and np.isfinite(v).all())
    return v


def prepare(a):
    pack=read(a.pack/'manifest.json',PACK)['matrices'];old=read(a.raw,RAW);storage=read(a.io,IO)
    wiki,play=captures(a.capture)
    inputs=np.stack([np.vstack((wiki[:,i],play[:,i])) for i in (0,1)])
    require(inputs.shape==(2,24,14336) and inputs.dtype==np.float32)
    gold=np.zeros((2,50,4096),'f8')
    crc=checksum(a.crc);headers={}
    for i,n in enumerate(NAMES):
        d=i+3;v=old['layers'][n];meta=pack[n]
        require(v['depth']==d and v['stages']==meta['sha'][:d])
        headers[n]=storage['layers'][n]['header']
        x=np.stack([inputs[i,j] for j,k in CASES]).astype('f8')
        mask=np.array([np.unpackbits(np.frombuffer(bytes.fromhex(v[k][j]),'u1'),bitorder='little')
                       if k!='missing' else np.zeros(224,'u1') for j,k in CASES],bool).repeat(64,axis=1)
        selected,other=x*mask,x*~mask
        diff=np.zeros(50)
        count=0
        for row,p,_ in read_matrix(a.pack,wire_name(n),meta,d,crc):
            require(row==count*128 and len(p)==d);count+=1
            lo,hi=[decode(b,14336).astype('f8') for b in (p[:-1],p)]
            # Independent hybrid projection, not a call to the new word reader.
            out=selected@hi.T+other@lo.T
            gold[i,:,row:row+128]=out
            diff+=np.square(x@hi.T-out).sum(1)
        require(count==32)
        expected=[v['errors'][j][{'missing':0,'dynamic':1,'fixed':2}[k]] for j,k in CASES]
        np.testing.assert_allclose(diff,expected,atol=1e-16,rtol=1e-9)
    return dict(pack=PACK,capture=CAP,raw=RAW,io=IO,headers=headers,
                inputs=save(a.out/'inputs.npy',inputs),reference=save(a.out/'reference.npy',gold))


def host_fn(path):
    require(sha256_file(path)==HOST)
    fn=ct.CDLL(str(path)).hq_mbl1_host_decode
    p,s,t=ct.c_void_p,ct.c_size_t,ct.c_int
    fn.argtypes=[p,s,p,s,t,t,t,t,p];fn.restype=t
    return fn


def runtime(a,*,operator=None,cuda_pin=CUDA):
    fixture=read(a.fixture/'fixture.json',a.pin)
    require((fixture['pack'],fixture['capture'],fixture['raw'],fixture['io'])==(PACK,CAP,RAW,IO))
    # This check also prevents accidental execution directly on the unrestricted source tree.
    names={'manifest.json'}|{wire_name(n)+f'.{s}' for i,n in enumerate(NAMES) for s in range(i+2)}
    require({p.name for p in a.pack.iterdir()}==names and not (a.fixture/'reference.npy').exists() and
            {p.name for p in a.leaves.iterdir()}=={n+'.mbl1' for n in NAMES})
    cg=cgroup(2)
    xs=array(a.fixture/'inputs.npy',fixture['inputs'],(2,24,14336),'f4')
    mats=read(a.pack/'manifest.json',PACK)['matrices']
    crc=checksum(a.crc)
    gpu=a.mode=='gpu';idle=None
    px=max(sizes(mats[n],i+2)[1] for i,n in enumerate(NAMES))
    lb=replacement()[1]
    if gpu:
        import torch
        from mc1_band_device import BandGEMV
        from harpq.mixtral_wsl import check_idle,verify_cuda_mask
        require(torch.is_inference_mode_enabled() and sha256_file(a.library)==cuda_pin)
        idle=check_idle(GPU);verify_cuda_mask(GPU)
        op=(operator or BandGEMV)(a.library);dx=torch.from_numpy(xs).cuda()
        host=torch.empty(px,dtype=torch.uint8,pin_memory=True)
        leaf=torch.empty(lb,dtype=torch.uint8,pin_memory=True)
        gp=torch.empty_like(host,device='cuda');gl=torch.empty_like(leaf,device='cuda')
        require(host.is_pinned() and leaf.is_pinned());buf=host.numpy()
    else:
        fn=host_fn(a.library)
        buf=np.empty(px,'u1')
    values=[];rows=[]
    rd=CellReader(a.pack,{n:mats[n] for n in NAMES},direct=True,checksum=crc,auth_workers=4)
    try:
        for i,n in enumerate(NAMES):
            d=i+3;spec=(n,4096,14336,d,mats[n]['sha'][:d])
            wiki,play=np.split(xs[i],2)
            fixed=[masks(active[:1],calibration)[1][0] for active,calibration in ((wiki,play),(play,wiki))]
            for j,k in CASES:
                route_bytes=0
                if k=='fixed':
                    ids=np.flatnonzero(fixed[j//12]).tolist()
                elif gpu:
                    energy=dx[i,j].double().square().reshape(224,64).sum(-1)
                    rank=torch.argsort(energy,descending=True,stable=True)[:112].int().cpu()
                    route_bytes=rank.numel()*rank.element_size()
                    ids=sorted(rank.tolist())
                else:
                    dyn,_=masks(xs[i,j:j+1],xs[i,j:j+1]);ids=np.flatnonzero(dyn[0]).tolist()
                require(len(set(ids))==len(ids)==112)
                used,pf,pb=rd.load(n,d-1,buf)
                require(used==d-1 and (pf,pb)==sizes(mats[n],d-1))
                f=a.leaves/(n+('.absent' if k=='missing' else '.mbl1'))
                parts,reads=fetch(f,spec,fixture['headers'][n],ids,direct=True,checksum=crc)
                require(set(parts)==(set() if k=='missing' else set(ids)))
                data=leaf_wire(parts,4096,14336)
                if gpu:
                    gp[:pb].copy_(host[:pb],non_blocking=True)
                    if data:
                        leaf.numpy()[:len(data)]=np.frombuffer(data,'u1')
                        gl[:len(data)].copy_(leaf[:len(data)],non_blocking=True)
                    proj=op(gp[:pb],gl[:len(data)],dx[i,j],4096,14336,d)
                    # This blocking receipt copy also releases both pinned input buffers.
                    y=proj.cpu().numpy()
                else:
                    y=np.empty(len(ROWS),'f8');w=np.empty(14336,'f4')
                    for v,r in enumerate(ROWS):
                        require(fn(buf.ctypes.data,pb,data,len(data),4096,14336,d,r,w.ctypes.data)==0)
                        y[v]=w.astype('f8')@xs[i,j].astype('f8')
                values.append(y)
                rows.append(dict(layer=i,j=j,policy=k,ids=ids,reads=reads,prefix=[pf,pb],leaf_bytes=len(data),
                                 weight_h2d=(pb+len(data) if gpu else 0),route_d2h=route_bytes))
    finally:rd.close()
    peak=int((cg/'memory.peak').read_text())
    events=dict(line.split() for line in (cg/'memory.events').read_text().splitlines())
    require(0<peak<=2<<30 and events['oom']==events['oom_kill']=='0')
    return dict(mode=a.mode,fixture=a.pin,library=cuda_pin if gpu else HOST,rows=rows,scope=cg.name,peak=peak,
                idle=idle,input_h2d=xs.nbytes if gpu else 0,validation_d2h=len(values)*4096*4 if gpu else 0,
                output=save(a.out/'output.npy',np.stack(values)),timing=False)


def audit(a):
    fx=read(a.fixture/'fixture.json',a.pin);v=read(a.out/'raw.json',a.receipt)
    gpu=v['mode']=='gpu'
    require(v['mode'] in ('cpu','gpu') and v['fixture']==a.pin and
            (v['library'],v['timing'])==(CUDA if gpu else HOST,False) and len(v['rows'])==100 and
            (v['input_h2d'],v['validation_d2h'])==((2*24*14336*4,100*4096*4) if gpu else (0,0)))
    if gpu:
        from harpq.mixtral_wsl import verify_admission
        verify_admission(GPU,v['idle'])
    else:require(v['idle'] is None)
    gold=array(a.fixture/'reference.npy',fx['reference'],(2,50,4096),'f8').reshape(100,4096)
    out=array(a.out/'output.npy',v['output'],(100,4096 if gpu else 4),'f4' if gpu else 'f8')
    ref=gold if gpu else gold[:,ROWS]
    np.testing.assert_allclose(out,ref,rtol=2e-5 if gpu else 1e-9,atol=3e-5 if gpu else 1e-12)
    raw=read(a.raw,RAW);logs=read(a.io,IO)['layers'];index=read(a.pack/'manifest.json',PACK)['matrices']
    file=h2d=d2h=0;maxreads=0
    for t,row in enumerate(v['rows']):
        i,case=divmod(t,50);j,k=CASES[case];n=NAMES[i]
        expected=raw['layers'][n]['dynamic' if k=='missing' else k][j]
        mask=np.unpackbits(np.frombuffer(bytes.fromhex(expected),'u1'),bitorder='little').astype(bool)
        require((row['layer'],row['j'],row['policy'])==(i,j,k) and row['ids']==np.flatnonzero(mask).tolist())
        reads=[] if k=='missing' else logs[n]['cases'][case]['reads']
        lf,lh=(0,0) if k=='missing' else replacement()
        pf,pb=sizes(index[n],i+2)
        require(row['reads']==reads and sum(v for _,v in reads)==lf and row['leaf_bytes']==lh and
                row['prefix']==[pf,pb] and row['weight_h2d']==(pb+lh if gpu else 0) and
                row['route_d2h']==(448 if gpu and k!='fixed' else 0))
        file+=lf+pf;h2d+=row['weight_h2d'];d2h+=row['route_d2h'];maxreads=max(maxreads,len(reads))
    return dict(mode=v['mode'],receipt=a.receipt,fixture=a.pin,output=v['output'],cases=100,selected=96,
                missing=4,checked_values=int(out.size),max_abs=float(np.max(np.abs(out-ref))),file=file,
                weight_h2d=h2d,route_d2h=d2h,peak=v['peak'],max_leaf_reads=maxreads,passed=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for cmd,fields in [('prepare','pack capture raw io crc out'),('execute','fixture pack leaves crc library out'),
                       ('audit','fixture pack raw io out')]:
        s=sub.add_parser(cmd)
        for field in fields.split():s.add_argument(field,type=Path)
        if cmd!='prepare':s.add_argument('pin')
        if cmd=='execute':s.add_argument('mode',choices=('cpu','gpu'))
        if cmd=='audit':s.add_argument('receipt')
    a=p.parse_args()
    if a.command=='execute' and a.mode=='gpu':
        import torch
        from harpq.mixtral_wsl import gpu_lock
        with gpu_lock(GPU),torch.inference_mode():result=runtime(a)
    else:result={'execute':runtime,'prepare':prepare,'audit':audit}[a.command](a)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
