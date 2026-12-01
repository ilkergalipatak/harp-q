"""Admit direct MB1 GEMV at every precision, then separately admit the actual selected up pages."""
import argparse
import ctypes as ct
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import time
import numpy as np

from audit_micro_teacher import archive,ledger,read,require
from audit_micro_wire import GPU,MANIFEST,MAP,verify_admission
from qualify_base_inflate import cases
from screen_base_transport import sources,physical_cells
from screen_down_transport import MID
from harpq.anchor_native import CompactReader
from harpq.anchor_packets import decode_stripe,length,read_matrix
from harpq.anchor_residency import sizes
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mask_base import MaskBaseCodec
from harpq.mistral_cell_reader import CellReader
from harpq.mistral_cells import decode as decode_cell
from harpq.qgroup import reorder_chunks
from harpq.qleaf import LeafIndex,open_pages,read_selected

SCREEN='ac9e06c53280f4e2e40100835f7d9cec68cf22651c1acd0b2a0347a0276045cb'
LIB='6db3dd73bf37c454dd930432fc219340c412fb05efb8fb102858837a5b23e1f2'
RAW='e96500ce029fc3181341680f3955010864aea2adf3d644c940eb79c02595840f'
MC1='d9d8c6c812ab274145f5ea67de01600cc4f3fb4f982e0d010c17ef9abc0a8461'


def roster(a,groups,cap):
    report=read(a.mask/'verified.json',SCREEN);require(report['advance'])
    rows=read(a.mask/'stages.json',report['stages'])['rows']
    base=a.mask.parent/'transport-base-v1';sel,_,_=cases(base,groups,cap)
    mid=a.mask.parent/'replicate-midpoint-v1';mats={n:m for _,idx,_ in groups for n,m in idx.items()}
    plans=[p for g,_,_,p in physical_cells(mid,mats) if g==cap];require(len(plans)==2 and plans[0]==plans[1])
    prior=read(mid/'verified.json',MID);pins=ledger(mid/'receipts.sha256',prior['ledger'])
    tag='g2-physical-wiki';res=read(mid/tag/'result.json',pins[tag+'/result.json'])
    _,choices=archive(mid/tag/'own.npz',res['panels']['own']['archive'],19)
    ids=np.sort(choices[16,0].astype('i4'));require(len(ids)==472 and len(np.unique(ids))==472)
    return {n:(5 if n.endswith('.up_proj') else plans[0][n]) for n in sel},rows,ids


def stages(a,n,groups,crc,ids):
    root,idx,cell=next(v for v in groups if n in v[1]);m=idx[n];r,c=m['shape'];up=n.endswith('.up_proj')
    dep=2 if up else 4;f,b=sizes(m,dep);buf=np.empty(b,'u1')
    rd=(CellReader if cell else CompactReader)(root,{n:m},checksum=crc)
    try:require(rd.load(n,dep,buf)==(dep,f,b))
    finally:rd.close()
    offsets=np.cumsum([0]+[r//128*length(c,j) for j in range(dep)])
    parts=[buf[lo:hi] for lo,hi in zip(offsets[:-1],offsets[1:])]
    pages=slot=None
    if up:
        # Uniform W6/W8 are semantic checks only; the timed/serving arm uses the detached pages below.
        orig=read(a.anchor/'manifest.json',MANIFEST)['matrices'][n]
        with np.load(BytesIO(bound_bytes(a.maps,MAP,2<<20)),allow_pickle=False) as z:perm=z['p'][0]
        require(n=='model.layers.0.mlp.up_proj')
        grouped=reorder_chunks([v for _,v,_ in read_matrix(a.anchor,n,orig,4,crc)],c,perm)
        tail=[np.frombuffer(b''.join(v[j] for v in grouped),'u1') for j in range(4)]
        require(all(np.array_equal(x,y) for x,y in zip(parts,tail[:2],strict=True)))
        parts.extend(tail[2:])
        index=LeafIndex(bound_bytes(root/(n+'.table'),m['catalog'],m['table_bytes']),m['catalog'],n,MAP,r)
        raw=np.empty(ids.size*4096+4095,'u1');off=(-raw.ctypes.data)%4096;pages=raw[off:off+ids.size*4096]
        fd=open_pages(root/(n+'.pages'),r//4);require(fd is not None)
        try:read_selected(fd,memoryview(pages),ids,index,rd.receipts[(n,1,m['sha'][1])],crc)
        finally:os.close(fd)
        require(np.array_equal(pages.reshape(-1,4096),parts[2].reshape(-1,4096)[ids]))
        slot=np.full(r//4,-1,'i4');slot[ids]=np.arange(len(ids),dtype='i4')
    return (r,c),parts,cell,pages,slot


def numpy_reference(parts,r,c,x,cell,slot):
    ans=np.empty((4,r),'f8');xx=x.astype('f8')
    for j in range(r//128):
        stripe=[memoryview(p)[j*length(c,i):(j+1)*length(c,i)] for i,p in enumerate(parts)]
        for depth in range(1,5):
            w=(decode_cell if cell else decode_stripe)(stripe[:depth],c)
            ans[depth-1,j*128:(j+1)*128]=w.astype('f8') @ xx
    out=list(ans)
    if slot is not None:out.append(np.where(np.repeat(slot>=0,4),ans[2],ans[1]))
    return out


class Operators:
    def __init__(self,a):
        paths=[a.raw,a.cell,a.mask/'fused-v1/build/native/cuda/libharpq_mask_project.so']
        require([sha256_file(p) for p in paths]==[RAW,MC1,LIB]);self.libs=[ct.CDLL(str(p)) for p in paths]
        ptr,z,i=ct.c_void_p,ct.c_size_t,ct.c_int
        self.raw,self.cell,self.mixed,self.mask=(self.libs[0].hq_anchor_project,self.libs[1].hq_mc1_project,
                                                 self.libs[0].hq_anchor_mixed_pages,self.libs[2].hq_mask_project)
        self.raw.argtypes=self.cell.argtypes=[ptr,z,ptr,ptr,i,i,i,i,ptr]
        self.mixed.argtypes=[ptr,z,ptr,z,ptr,ptr,ptr,i,i,ptr]
        self.mask.argtypes=[ptr,z,z,i,ptr,z,ptr,ptr,ptr,i,i,i,i,ptr]

    def launch(self,masked,data,bsize,mode,pages,slot,x,y,r,c,d,cell,stream):
        b,n=data.data_ptr(),data.numel();xp,yp=x.data_ptr(),y.data_ptr()
        pp,pn,sp=(pages.data_ptr(),pages.numel(),slot.data_ptr()) if d==5 else (None,0,None)
        if masked:rc=self.mask(b,n,bsize,mode,pp,pn,sp,xp,yp,r,c,d,int(cell),stream)
        elif d==5:rc=self.mixed(b,n,pp,pn,sp,xp,yp,r,c,stream)
        else:rc=(self.cell if cell else self.raw)(b,n,xp,yp,r,c,d,1,stream)
        require(rc==0)


def prepare(a,groups,n,row,ids,crc,codec):
    (r,c),parts,cell,pages,slot=stages(a,n,groups,crc,ids)
    wire,_=codec.encode(parts[0],r,c)
    require(sha256(wire).hexdigest()==row['encoded'] and sha256(parts[0]).hexdigest()==row['sha']
            and np.array_equal(codec.decode(wire,r,c),parts[0]))
    x=np.random.default_rng(24166+c).standard_normal(c).astype('f4')
    return r,c,parts,cell,pages,slot,wire,x


def validate_matrix(op,inputs):
    import torch
    r,c,parts,cell,pages,slot,wire,x=inputs
    refs=numpy_reference(parts,r,c,x,cell,slot);out={}
    def gpu(a):return torch.from_numpy(np.array(a,copy=True)).cuda()
    gx=gpu(x);ys=[torch.empty(r,device='cuda',dtype=torch.float32) for _ in range(2)]
    gp,gs=(None,None) if slot is None else (gpu(pages),gpu(slot))
    stream=torch.cuda.current_stream().cuda_stream
    for d,ref in enumerate(refs,1):
        residual=parts[1:(2 if d==5 else d)]
        arrays=[np.concatenate([b,*residual]) for b in (parts[0],wire)]
        for j,b in enumerate(arrays):
            op.launch(j,gpu(b),len(wire),int(wire[0]),gp,gs,gx,ys[j],r,c,d,cell,stream)
        control,test=[v.cpu().numpy() for v in ys]
        require(np.array_equal(control.view('u4'),test.view('u4')))
        rel=float(np.linalg.norm(test-ref)/np.linalg.norm(ref))
        require(rel<=1e-5 and np.allclose(test,ref,rtol=3e-5,atol=5e-5))
        out[str(d)]=dict(digest=sha256(test).hexdigest(),rel=rel,abs=float(np.abs(test-ref).max()),
                         raw=len(arrays[0]),wire=len(arrays[1]),pages=0 if d!=5 else pages.size)
    return out


def run(a,groups):
    import torch
    from budget_scope import cgroup
    from harpq import mixtral_wsl as wsl
    from harpq.mistral_packing import native_checksum
    from screen_k_attest import CRC
    cg=cgroup(a.cap);plan,rows,ids=roster(a,groups,a.cap)
    require(sha256_file(a.crc)==CRC and sha256_file(a.mask/'host.so')==read(a.mask/'verified.json',SCREEN)['lib'])
    crc=native_checksum(a.crc);codec=MaskBaseCodec(a.mask/'host.so');records={}
    with wsl.gpu_lock(GPU),torch.inference_mode():
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);start=time.monotonic_ns();op=Operators(a)
        for n in plan:records[n]=validate_matrix(op,prepare(a,groups,n,rows[n],ids,crc,codec))
        end=time.monotonic_ns();peak=torch.cuda.max_memory_reserved()
    ev=dict(l.split() for l in (cg/'memory.events').read_text().splitlines());require(ev['oom']==ev['oom_kill']=='0')
    return dict(scope=cg.name,cap=a.cap,start=start,end=end,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                gpu=GPU,idle=idle,screen=SCREEN,lib=LIB,swap=0,host_peak=int((cg/'memory.peak').read_text()),
                reserved=peak,plan=plan,records=records,ids=sha256(ids.astype('<i4')).hexdigest())


def audit(a,groups):
    both={};prev=None
    for g,pin in zip((2,4),a.pins,strict=True):
        r=read(a.study/f'cap-{g}.json',pin);verify_admission(GPU,r['idle'])
        plan,rows,ids=roster(a,groups,g)
        require(r['plan']==plan and set(r['records'])==set(plan) and r['ids']==sha256(ids.astype('<i4')).hexdigest()
                and (r['cap'],r['swap'],r['gpu'],r['screen'],r['lib'])==(g,0,GPU,SCREEN,LIB)
                and 0<r['host_peak']<=g<<30 and r['reserved']>0 and r['scope'].startswith('run-') and r['start']<r['end'])
        for n,cases_ in r['records'].items():
            require(set(cases_)==set('12345' if plan[n]==5 else '1234'))
            for dep,v in cases_.items():
                require(v['wire']-v['raw']==rows[n]['wire']-rows[n]['plain'] and 0<=v['rel']<=1e-5
                        and np.isfinite(v['abs']) and len(bytes.fromhex(v['digest']))==32 and
                        v['pages']==(len(ids)*4096 if dep=='5' else 0))
        if prev:require(r['records']==prev['records'] and r['scope']!=prev['scope'] and r['start']>=prev['end'] and r['boot']==prev['boot'])
        prev=r;both[str(g)]=dict(pin=pin,host_peak=r['host_peak'],reserved=r['reserved'])
    return dict(caps=both,plan=plan,records=prev['records'],passed=True,lib=LIB,screen=SCREEN)


def arguments():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    for cmd in ('run','audit'):
        s=sub.add_parser(cmd)
        for k in ('mask','anchor','group','mc1'):s.add_argument(k,type=Path)
        if cmd=='run':
            for k in ('maps','crc','raw','cell'):s.add_argument(k,type=Path)
            s.add_argument('cap',type=int,choices=(2,4))
        else:s.add_argument('study',type=Path);s.add_argument('pins',nargs=2)
    return p.parse_args()


if __name__=='__main__':
    a=arguments();groups=sources(a.anchor,a.group,a.mc1)
    print(json.dumps((run if a.cmd=='run' else audit)(a,groups),sort_keys=True,allow_nan=False))
