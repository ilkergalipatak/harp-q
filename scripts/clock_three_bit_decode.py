"""Matched WSL2 batch-one Mistral clock; see docs/MISTRAL_THREE_BIT_DECODE_CLOCK.md.

Use a fresh private output directory. Inputs G,L,C,B,M,S,T,I,R are absolute
paths, deliberately not downloaded or discovered by this program. Execute in
a 4 GiB no-swap scope with the registered physical GPU UUID and PYTHONPATH
including the local scripts and the pinned gguf-py distribution.
"""
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import time

import numpy as np
import torch as t
from transformers.cache_utils import DynamicCache

import score_gguf_control as g
from budget_scope import cgroup, read_bytes
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.mixtral_wsl import check_idle, gpu_lock, verify_cuda_mask

def env(k):
    return Path(os.environ[k])

class Banks:
    def __init__(self):
        pins=['142c258be1685566ad3aec91564512a775f212a294cfee865819b2d749e7eb3c','0d8d2cfe74bca084f2d11deeed07c910214f0dd324fdb5250d03fd0691f349eb']
        self.ix=[]; self.fds={}; self.crc=native_checksum(env('C'))
        for root,pin in zip([env('B'),env('S')],pins):
            manifest=root/'manifest.json'
            assert sha256_file(manifest)==pin
            for n,(size,h) in json.loads(manifest.read_bytes())['files'].items():
                path=root/n
                assert path.stat().st_size==size and sha256_file(path)==h
                if n.endswith('.pack'):
                    fd=os.open(path,os.O_RDONLY|os.O_DIRECT|os.O_NOFOLLOW)
                    assert fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_DIRECT
                    self.fds[n]=fd
            self.ix.append((root/'index.bin').read_bytes())
        self.buf=mmap.mmap(-1,8*458752); self.total=0
    def read(self,name,row,count):
        size={'static.pack':458752,'base.pack':327680,'res.pack':262144,'mid.pack':139264}[name]
        with memoryview(self.buf)[:size*count] as view:
            assert os.preadv(self.fds[name],[view],size*row)==len(view)
            self.total+=len(view)
            for j in range(count):
                item=bytes(view[size*j:size*(j+1)]); idx=row+j
                if name=='static.pack':
                    crc,digest=struct.unpack_from('<I32s',self.ix[1],idx*36)
                else:
                    a,b,h,g,parent=struct.unpack_from('<II32s32s32s',self.ix[0],idx*104)
                    assert parent==h
                    crc,digest=(a,h) if name=='base.pack' else (b,g)
                assert self.crc(item)==crc and hashlib.sha256(item).digest()==digest
            return bytearray(view)


def to_gpu(data):
    return t.frombuffer(data,dtype=t.uint8).to('cuda')

def three(x):
    stripes=x.reshape(-1,229376)
    header=stripes[:,:32768].reshape(-1,16)
    a,b,c=header[:,4:8],header[:,8:12],header[:,12:16]
    scale=t.cat((a%64,(c%16)+16*(a//64)),1)
    minimum=t.cat((b%64,(c//16)+16*(b//64)),1)
    step=header[:,:2].contiguous().view(t.float16).float()*scale
    zero=header[:,2:4].contiguous().view(t.float16).float()*minimum
    planes=stripes[:,32768:].reshape(-1,3,65536,1)
    lanes=t.arange(8,device=x.device,dtype=t.uint8)
    bits=((planes>>lanes)&1).reshape(-1,3,524288)
    code=(bits[:,0]*2+bits[:,1]*4+bits[:,2]*8).float()+0.5
    return (step.unsqueeze(2)*code.reshape(-1,8,32)-zero.unsqueeze(2)).reshape(-1,128,4096)



class Engine:
    def __init__(self,disk_factory=Banks):
        self.disk=disk_factory();self.common={};self.pending=None
        self.w=t.empty((2,14336,4096),device='cuda');self.visits=[]
        assert sha256_file(env('T'))=='fa417ab0cff9a5d5ad72f2e8f64e7c35dd18716d9918d5a6452439174f3a23ad' and sha256_file(env('M'))=='d000aa0ddf616380a1e45544712b58dab3533e3cfb12354354ab7630036f0d62'
        self.frac=t.jit.load(str(env('T')),map_location='cuda')
        self.mask=np.unpackbits(np.fromfile(env('M'),'u1'),bitorder='little').reshape(32,112).astype(bool)
        self.means=t.tensor(np.fromfile(env('B')/'centers.f32','<f4').reshape(32,2,4),device='cuda')
    def fill(self,i):
        self.visits.append(i)
        for j in range(0,112,8):
            k=112*i+j
            if self.arm=='static':
                z=three(to_gpu(self.disk.read('static.pack',k,8)))
            else:
                top=to_gpu(self.disk.read('base.pack',k,8))
                ids=np.flatnonzero(self.mask[i,j:j+8])
                low=t.zeros((8,262144),device='cuda',dtype=t.uint8)
                if len(ids):
                    body=b''.join(self.disk.read('res.pack',k+int(p),1) for p in ids)
                    low[t.tensor(ids,device='cuda')]=to_gpu(bytearray(body)).view(-1,262144)
                flags=t.tensor(self.mask[i,j:j+8].repeat(2),device='cuda')
                z=self.frac(top,low.flatten(),self.means[i].repeat(8,1),flags)
            self.w[:,128*j:128*(j+8)].copy_(z.reshape(8,2,128,4096).transpose(0,1).reshape(2,1024,4096))
    def linear(self,n,x,unused):
        if n in self.common:return t.nn.functional.linear(x,self.common[n])
        i=int(n.split('.')[2])
        if n.endswith('.gate_proj'):
            assert self.pending is None
            self.fill(i);self.pending=i;weight=self.w[0]
        else:
            assert n.endswith('.up_proj') and self.pending==i
            self.pending=None;weight=self.w[1]
        return t.nn.functional.linear(x,weight)


def request(engine,net,state,order,ids,ref,arm,row,warm,*,layout_witness=False,expected=None,epoch_ns=None,seal_last=False):
    engine.arm=arm; assert engine.pending is None
    cache=DynamicCache(); results=[]
    for step in range(9):
        tok=ids[row,:16] if step==0 else ids[row,15+step:16+step]
        # Input IDs ready at request receipt; synchronize before the stopwatch.
        x=t.as_tensor(tok.copy(),device='cuda')[None,:]
        state.names.clear();engine.visits.clear();before=engine.disk.total
        if layout_witness or expected is not None:
            prior_calls=engine.disk.calls
        t.cuda.synchronize();start_io=read_bytes();begin=time.perf_counter_ns()
        out=net(input_ids=x,past_key_values=cache,use_cache=True)
        logit=out.logits[0,-1];top=int(logit.argmax().item())
        t.cuda.synchronize();stop=time.perf_counter_ns();guest=read_bytes()-start_io
        bill=engine.disk.total-before;pos=15+step
        assert engine.visits==list(range(32)) and state.names==order and engine.pending is None
        assert bill==(expected[0] if expected is not None else (1568 if arm=='static' else 1596)<<20)
        if not warm:assert guest==bill,(arm,row,step,guest,bill)
        arrays=tuple(cache.key_cache)+tuple(cache.value_cache)
        assert out.past_key_values is cache and len(arrays)==64
        assert all(v.device==x.device and v.shape==(1,8,pos+1,128) and v.dtype==t.float32 for v in arrays)
        gold=ids[row,pos+1];lz=float(t.logsumexp(logit.double(),0))
        le=abs(lz-ref['lz'][row,pos]);ke=abs(float(logit[int(gold)])-ref['known'][row,pos])
        assert top==ref['top'][row,pos] and max(le,ke)<0.004,(arm,row,step,le,ke,top==ref['top'][row,pos])
        results.append(dict(step=step,ns=stop-begin,payload=bill,guest=guest,lz_err=float(le),target_err=float(ke),kv=sum(v.nbytes for v in arrays)))
        if expected is not None:
            calls=engine.disk.calls-prior_calls
            assert calls==expected[1]
            results[-1]["calls"]=calls
        if epoch_ns is not None and step==0:
            results[-1]["first"]=stop-epoch_ns
        if seal_last:
            results[-1]["seal"]=hashlib.sha256(logit.contiguous().cpu().numpy()).hexdigest()
        if layout_witness:
            calls=engine.disk.calls-prior_calls
            assert not engine.disk.todo and calls=={"group":896,"harp":2352,"static":448}[arm]
            results[-1].update(calls=calls,digest=hashlib.sha256(out.logits.contiguous().cpu().numpy()).hexdigest())
    return dict(arm=arm,row=row,warm=warm,steps=results)



def greedy(e,net,state,order,ids,ref,arm,row,warm):
    e.arm=arm;cache=DynamicCache();prefix=ids[row,:16].tolist();ys=[];records=[]
    for j in range(9):
        x=t.tensor([prefix if j==0 else prefix[-1:]],device='cuda')
        e.visits.clear();state.names.clear();price=e.disk.total;t.cuda.synchronize()
        io=read_bytes();start=time.perf_counter_ns()
        out=net(input_ids=x,past_key_values=cache,use_cache=True)
        y=out.logits[0,-1];token=int(y.argmax().item());t.cuda.synchronize()
        ns=time.perf_counter_ns()-start;guest=read_bytes()-io;paid=e.disk.total-price
        assert paid==(1568 if arm=='static' else 1596)<<20 and (warm or guest==paid)
        assert state.names==order and e.visits==list(range(32)) and e.pending is None
        kv=tuple(cache.key_cache)+tuple(cache.value_cache)
        assert out.past_key_values is cache and len(kv)==64 and all(v.device==x.device and v.shape==(1,8,len(prefix),128) and v.dtype==t.float32 for v in kv)
        if j==0:assert token==ref['top'][row,15]
        records.append(dict(step=j,ns=ns,guest=guest,price=paid,kv=sum(v.nbytes for v in kv)))
        ys.append(y.detach().clone());prefix.append(token)
        if token==2:break
    state.names.clear();e.visits.clear()
    full=net(input_ids=t.tensor([prefix[:-1]],device='cuda'),use_cache=False)
    z=full.logits[0,15:];direct=t.stack(ys)
    assert full.past_key_values is None and state.names==order and e.visits==list(range(32)) and z.shape==direct.shape
    error=float((z-direct).abs().max());assert error<.004 and t.equal(z.argmax(-1),direct.argmax(-1))
    return dict(steps=records,max_error=error,eos=prefix[-1]==2,arm=arm,row=row,warm=warm)


def run(self_fed=False,*,disk_factory=Banks,trial=None,engine_factory=Engine,refinement=None):
    if not __debug__:
        raise RuntimeError('receipt assertions must be enabled')
    if any(Path.cwd().glob('*.json')):
        raise FileExistsError('use a fresh output directory')
    with gpu_lock(g.GPU),t.inference_mode(),t.jit.optimized_execution(False):
        cg=cgroup(4);idle=check_idle(g.GPU);verify_cuda_mask(g.GPU)
        t.cuda.set_per_process_memory_fraction((16<<30)/t.cuda.get_device_properties(0).total_memory,0)
        t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
        e=engine_factory(disk_factory);b=g.Weights(env('G'),env('L'))
        ix={n:{'shape':list(v[1])} for n,v in b.spec.items() if not n.endswith('.weight')}
        net,state,order,shared,cfg=g.anchor_skeleton(ix,e);refs={}
        if refinement is None:
            refinement=(env('R'),'0d36e210cd8927e883d2b3bd034616d9cec4df688861b5f3e3ae437f1c6d2cc5')
        for arm,path,pin in [('static',env('S')/'quality','7fe2985a704f324d1a878b5d8a832f42cf72b406cca11f4bdfc60c3db7a79670'),('harp',*refinement)]:
            assert sha256_file(path/'result.json')==pin
            doc=json.loads((path/'result.json').read_bytes());assert doc['inputs']==g.CAL_INPUT and sha256_file(path/'graph.npz')==doc['output']
            with np.load(path/'graph.npz') as f:refs[arm]={k:f[k] for k in ('known','top','lz')}
        live=0
        for n in sorted(b.spec):
            if n.endswith(('mlp.gate_proj','mlp.up_proj')):continue
            w=b.tensor(n);assert b.audit[n]==doc['tensors'][n];live+=w.nbytes
            if n in shared:
                prefix,attr=n.rsplit('.',1);setattr(net.get_submodule(prefix),attr,t.nn.Parameter(w,requires_grad=False))
            else:e.common[n]=w
        assert len(b.audit)==227 and live==13934542848 and sha256_file(env('I'))==g.CAL_INPUT
        net.model.rotary_emb=g.MistralRotaryEmbedding(cfg,device='cuda');net.eval()
        ids=np.fromfile(env('I'),'<i8').reshape(64,64)
        if trial is not None:
            trial(e,net,state,order,ids,refs,cg,live)
        for row in (() if trial is not None else ((-1,0,1) if self_fed else (-1,0,1,2,3))):
            for arm in (('static','harp') if row%2==0 else ('harp','static')):
                if self_fed:
                    rec=greedy(e,net,state,order,ids,refs[arm],arm,4 if row<0 else 5+row,row<0)
                else:
                    rec=request(e,net,state,order,ids,refs[arm],arm,4 if row<0 else row,row<0)
                rec.update(peak=t.cuda.max_memory_reserved(),scope=cg.name,common=live)
                with open(f'{row}.{arm}.json','x') as f:json.dump(rec,f,sort_keys=True)
                print(row,arm,'verified',flush=True)
        with open('done.json','x') as f:json.dump(dict(gpu=g.GPU,idle=idle,scope=cg.name,host=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text(),device=t.cuda.max_memory_reserved(),torch=t.__version__),f,sort_keys=True)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-fed",action="store_true")
    run(parser.parse_args().self_fed)
