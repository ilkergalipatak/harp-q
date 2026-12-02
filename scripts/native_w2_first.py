"""Sealed B1 feed-forward packets and HQRA attention, single-device causal decode."""
import argparse
import ctypes as ct
from pathlib import Path
from time import monotonic_ns
import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from anchor_device import DirectEngine,attach_shared
from audit_qcompact import LIB
from audit_rank_budget import MANIFEST,read
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.anchor_native import CompactReader
from harpq.anchor_residency import sizes
from harpq.b1_reader import Reader,cost,placement
from harpq.ffn_floor import NAMES
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_history import spans
from harpq.mistral_packing import native_checksum
from harpq.qresident import DirectRow,INDEX,ROWS,NAME
from harpq.qsmall import admission_limits
from qgroup_study import CRC,GPU,write
from score_ffn_floor import INPUT
from score_w2_first import ARMS,validate
from harpq.w2_first import TAGS
from harpq.w2_sparse import load_page

BANK='8e6085ea9ff4e54179940d8bc6b96eeaf41ad8826d4380e862524ab7f6c2b6ea'
KERNEL='da3c18c2360f4e352780679e7f878372da42729a2479cfb08028c44ed175cfc8'
SIDE='1a07f56b8c3ec0fa3dbb9384c54138fb9800927d16bb0a53cd19f2e5f4ffd4e2'
CORRECT='c9788b681cef55f5bdd636a78bee0c7c351f256681abad07451b09f48395a224'

class Exceptions:
    def __init__(self,root,kernel,device):
        if sha256_file(kernel)!=CORRECT:raise ValueError('wrong exception kernel')
        self.lib=ct.CDLL(str(kernel.resolve()));self.call=self.lib.hq_b1_exception
        self.call.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_void_p,*([ct.c_int]*4),ct.c_void_p]
        self.call.restype=ct.c_int
        self.root=root;self.meta=read(root/'manifest.json',SIDE)['matrices']
        self.slots={n:int(n.split('.')[2]) for n in NAMES if n.endswith('.down_proj')}
        if any((root/(n+'.random')).exists() or (n not in self.slots and (root/(n+'.top')).exists()) for n in NAMES):
            raise ValueError('unselected exception pages visible')
        self.pool=torch.empty((32,1536),dtype=torch.uint8,device=device)
        self.resident=set();self.read=self.h2d=self.calls=0
    def apply(self,n,p,x,y,r,c,mode,d):
        if n not in self.slots or d!=2:return
        slot=self.pool[self.slots[n]]
        if n not in self.resident:
            body=load_page(self.root/(n+'.top'),n,BANK,r*c,self.meta[n]['top'])
            if body is None:return
            slot.copy_(torch.from_numpy(np.frombuffer(body,'u1').copy()))
            self.resident.add(n);self.read+=4096;self.h2d+=slot.numel()
        x=x.contiguous()
        rc=self.call(p.data_ptr(),p.numel(),slot.data_ptr(),slot.numel(),x.data_ptr(),y.data_ptr(),
            r,c,'sgt'.index(mode),x.shape[0]*x.shape[1],torch.cuda.current_stream(x.device).cuda_stream)
        if rc:raise RuntimeError(f'exception launch failed: {rc}')
        self.calls+=1

class B1Fused:
    def __init__(self,path):
        if sha256_file(path)!=KERNEL:raise ValueError('unregistered B1 kernel')
        self.lib=ct.CDLL(str(path.resolve()));self.call=self.lib.hq_b1_project
        self.call.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_void_p,*([ct.c_int]*5),ct.c_void_p]
        self.call.restype=ct.c_int
    def __call__(self,p,x,r,c,mode,d):
        if (not torch.is_inference_mode_enabled() or not p.is_cuda or x.device!=p.device or p.dtype!=torch.uint8
                or p.ndim!=1 or not p.is_contiguous() or x.ndim!=3 or x.shape[-1]!=c or x.dtype!=torch.float32):
            raise ValueError('invalid packed projection arguments')
        x=x.contiguous();y=x.new_empty((*x.shape[:2],r))
        rc=self.call(p.data_ptr(),p.numel(),x.data_ptr(),y.data_ptr(),r,c,'sgt'.index(mode),d,
                     x.shape[0]*x.shape[1],torch.cuda.current_stream(x.device).cuda_stream)
        if rc:raise RuntimeError(f'B1 CUDA launch failed: {rc}')
        return y

class Mixed:
    def __init__(self,root,ix,bank,meta,mode,crc):
        self.att=CompactReader(root,{n:m for n,m in ix.items() if n not in meta},checksum=crc)
        self.ff=Reader(bank,meta,mode,crc);self.max_payload=max(self.att.max_payload,self.ff.max_payload)
    def load(self,n,*args,**kw):return (self.ff if n in self.ff.meta else self.att).load(n,*args,**kw)
    def close(self):self.ff.close();self.att.close()

class Engine(DirectEngine):
    def linear(self,n,x,prefix):
        buf,d=self.acquire(n,x,prefix);r,c=self.index[n]['shape']
        if n not in self.reader.ff.meta:return self.op(buf,x,r,c,d)
        y=self.b1(buf,x,r,c,self.mode,d)
        if self.ex is not None:self.ex.apply(n,buf,x,y,r,c,self.mode,d)
        return y

@torch.inference_mode()
def run(a):
    cg=cgroup(a.gib);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    ids=np.frombuffer(bound_bytes(a.inputs,INPUT,32768),'<i8').reshape(64,64)[a.row]
    ix=read(a.pack/'manifest.json',MANIFEST)['matrices'];doc=read(a.bank/'manifest.json',BANK);meta=doc['matrices']
    mode,depth=ARMS[a.arm];plan={n:depth if n in NAMES else 4 for n in ix}
    if not validate(doc) or set(meta)!=set(NAMES) or sha256_file(a.kernel)!=LIB or sha256_file(a.lib)!=CRC:
        raise ValueError('wrong source or executable identity')
    if a.replacement:
        from harpq.w4_activation import CATALOG,replacement
        overlay=read(a.replacement,CATALOG)
        if a.arm!='t4' or not a.side or (overlay['format'],overlay['base'],overlay['side'])!=('B1-T1-ACT-1',BANK,SIDE):
            raise ValueError('wrong replacement prefix')
        meta=replacement(meta,overlay['matrices'],'block')
    for n in meta:
        if (any((a.pack/f'{n}.{i}').exists() for i in range(4))
                or any((a.bank/(n+'.'+k)).exists() for k in {'s0','s1','g0','g1','t1','t2','t3'}-set(TAGS[mode][:depth]))):
            raise ValueError('undeclared alternative FFN available')
    gc,rc,cap=admission_limits(a.gib);torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)
    costs={n:cost(meta[n],mode,depth) if n in meta else sizes(m,4) for n,m in ix.items()}
    crc=native_checksum(a.lib)
    e=Engine(a.pack,ix,a.kernel,crc,reader_type=lambda *args,**kw: Mixed(a.pack,ix,a.bank,meta,mode,crc))
    if a.side and ((a.gib!=4 and not a.replacement) or a.arm not in ('s4','t4') or not a.correction):raise ValueError('wrong exception experiment')
    e.ex=Exceptions(a.side,a.correction,e.stream.device) if a.side else None
    e.mode=mode;e.b1=B1Fused(a.b1);e.plan=plan;e.slots=placement(costs,gc-(8<<20)-(e.ex.pool.numel() if e.ex else 0),rc-(8<<20))
    for tier,dev in [('gpu',e.stream.device),('ram','cpu')]:
        e.pools[tier]=torch.empty(sum(t[2] for t in e.slots.values() if t[0]==tier),dtype=torch.uint8,device=dev)
    rows=DirectRow(a.shared/NAME,bound_bytes(a.rowindex,INDEX,ROWS*32));logs=[];steps=[];pages=[]
    try:
        net,state,order,_,_=attach_shared(a.shared,ix,e,stream_input=True);state.prefix=plan;cache=DynamicCache()
        for lo,hi in spans():
            e.history.clear();e.sources.clear();state.names.clear()
            begin=monotonic_ns()
            x=np.frombuffer(b''.join(rows.read(int(t)) for t in ids[lo:hi]),'<u2').copy()
            y=net(inputs_embeds=torch.from_numpy(x).view(torch.bfloat16).cuda().float().view(1,hi-lo,4096),past_key_values=cache,use_cache=True)
            z=y.logits[0].cpu().numpy();ns=monotonic_ns()-begin
            if (state.names!=order or [v[:2] for v in e.history]!=[(n,plan[n]) for n in order]
                    or y.past_key_values is not cache or any(len(ts)!=32 or any(not t.is_cuda or t.shape!=(1,8,hi,128) for t in ts)
                    for ts in (cache.key_cache,cache.value_cache)) or not np.isfinite(z).all() or z.shape!=(hi-lo,32000)):
                raise ValueError('graph, prefix, causal cache or output drift')
            steps.append([lo,hi,sum(v[2] for v in e.history),sum(v[3] for v in e.history),ns]);logs.append(z)
            if e.ex:pages.append([e.ex.read,e.ex.h2d,e.ex.calls,len(e.ex.resident)])
            if lo%8==0:print('positions',hi,flush=True)
        dest=a.out/'scores.npy'
        with dest.open('xb') as f:np.save(f,np.concatenate(logs))
        write(a.out/'result.json',dict(inputs=INPUT,manifest=MANIFEST,bank=BANK,kernel=LIB,b1=KERNEL,arm=a.arm,
              row=a.row,gib=a.gib,gpu=GPU,idle=idle,scope=cg.name,events=(cg/'memory.events').read_text(),
              host_peak=int((cg/'memory.peak').read_text()),gpu_peak=torch.cuda.max_memory_reserved(),
              slots=e.slots,steps=steps,embedding_bytes=rows.bytes,output=sha256_file(dest),
              **(dict(replacement=CATALOG) if a.replacement else {}),
              **(dict(pages=pages,side=SIDE,correction=CORRECT) if e.ex else {})))
    finally:rows.close();e.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('arm',choices=('s4','t4','g2'))
    p.add_argument('row',type=int,choices=(0,32));p.add_argument('gib',type=int,choices=(2,4))
    for n in ('inputs','pack','shared','rowindex','lib','kernel','b1','bank','out'):p.add_argument(n,type=Path)
    p.add_argument('--side',type=Path);p.add_argument('--correction',type=Path);p.add_argument('--replacement',type=Path);a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
