"""HQLAN001 WSL/GPU-0 reproducibility worker. See docs/MISTRAL_PROTECTED_LANES.md.

Run fit, screen, pack {learned,fixed} and verify ARM from the study root.
Score from each private quality/ directory; pass the absolute arm path. Mask
terminal files and original res.pack in the worker's mount namespace.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path as P
import struct
from types import SimpleNamespace
from unittest.mock import patch

import gguf
from gguf.quants import Q4_K
import numpy as np
import torch as t

import score_gguf_control as g
from budget_scope import cgroup
from clock_three_bit_decode import Banks, env
from harpq import protected_lanes as codec
from harpq.integrity import sha256_file as H
from harpq.mistral_packing import native_checksum
from harpq.mixtral_wsl import check_idle, gpu_lock, verify_cuda_mask

def digits(raw):
 u=np.frombuffer(raw,'u1').reshape(-1,64)
 z=np.stack((u&51,(u>>2)&51),axis=2).reshape(-1,4,1,32)
 return ((z>>np.array([0,4],dtype='u1').reshape(1,1,2,1))&3).reshape(128,4096)

def cu(data):
 return t.frombuffer(bytearray(data),dtype=t.uint8).cuda()
def unpack(raw):
 return ((raw[...,None]>>t.arange(8,device='cuda',dtype=t.uint8))&1).reshape(raw.size(0),-1)
def weights(p,m,flag,tail=None):
 p=p.reshape(-1,163840);m=m.reshape(-1,69632)
 z=p[:,32768:].reshape(-1,64)
 z=t.stack((z&51,(z>>2)&51),-1).reshape(-1,4,32)
 hi=t.stack((z&3,(z>>4)&3),2).reshape(-1,128,4096)
 sg=unpack(m[:,:65536]).reshape_as(hi)
 lo=unpack(m[:,65536:]).reshape(-1,128,256)
 q=4*hi+2*sg
 if tail is None:
  q=q.float()+.5
  q[:,:,flag]=q[:,:,flag]+(lo.float()-.5)
 else:
  q[:,:,flag]+=lo
  q[:,:,~flag]+=unpack(tail.reshape(-1,61440)).reshape(-1,128,3840)
  q=q.float()
 z=p[:,:32768].reshape(-1,16);a,b,c=z[:,4:8],z[:,8:12],z[:,12:16]
 s=t.cat((a&63,(c&15)|((a>>2)&48)),1);n=t.cat((b&63,(c>>4)|((b>>2)&48)),1)
 step=z[:,:2].contiguous().view(t.float16).float()*s;off=z[:,2:4].contiguous().view(t.float16).float()*n
 return (step[:,:,None]*q.reshape(-1,8,32)-off[:,:,None]).reshape(-1,128,4096)

def catalog(p):
 pins={'learned':'c31c324ed20ecf10a811660877137b8f0f0cc25afbdfa52c65369b394f22da78','fixed':'96e3b9110a162fe6725ec1a09ad0ae146ddaad1b63a61c24cc0c4ff44082f8f3'}
 assert H(p/'catalog.bin')==pins[p.name]
 raw=(p/'catalog.bin').read_bytes();magic,n,c,l=struct.unpack_from('<8sIII',raw);assert magic==b'HQLAN001' and len(raw)==8192 and c==1024 and l==5120
 meta=json.loads(raw[20:20+n]);assert meta['arm']==p.name and not any(raw[20+n+c+l:])
 wire=raw[20+n+c:20+n+c+l]
 lanes=(np.unpackbits(np.frombuffer(wire,'u1'),bitorder='little').reshape(-1,5)@(1<<np.arange(5,dtype='u1'))).reshape(32,128,2)
 assert (lanes[:,:,0]<lanes[:,:,1]).all()
 return meta,lanes

def evaluate(mat,x,flag):
 sse=np.zeros(3);worst=0;checks=0;cu=lambda z:t.from_numpy(z.copy()).cuda()
 for j in range(0,14336,1024):
  b=mat.data[j:j+1024].reshape(-1,144);sc,mn=Q4_K.get_scale_min(b[:,4:16]);step=cu(b[:,:2].copy().view('<f2').astype('f4')*sc).view(-1,1);off=cu(b[:,2:4].copy().view('<f2').astype('f4')*mn).view(-1,1)
  q=cu(((b[:,16:].reshape(-1,4,1,32)>>np.array([0,4],'u1').reshape(1,1,2,1))&15).reshape(-1,32))
  z=(step*(.5-(q&1).float())).view(-1,4096)
  for k in range(3):
   e=z if k==0 else z.masked_fill(flag[k-1],0);dy=x@e.T;sse[k]+=dy.double().square().sum().item()
   if j==0:
    w=cu(Q4_K.dequantize_blocks(b[:2048]).reshape(128,4096));exact=(step[:16384]*q[:16384]-off[:16384]).view(128,4096);assert t.equal(w,exact)
    qhat=((q[:16384]&14).float()+.5).view(128,4096)
    if k:qhat=t.where(flag[k-1],q[:16384].view(128,4096).float(),qhat)
    got=(step[:16384]*qhat.view(-1,32)-off[:16384]).view(128,4096)
    check=x@got.T-x@w.T;diff=float((check-dy[:,:128]).norm()/dy[:,:128].norm());assert diff<.001;worst=max(worst,diff);checks+=1
 return sse,worst,checks

def fit():
    cg=cgroup(4);a=P(os.environ['A']);assert H(a/'result.json')=='f235e3419fcbac1da8f0a4113c232875a8ab4ca9a9d5f5e304c5e7c1e3fa7ca5'
    ar=json.loads((a/'result.json').read_bytes());maps=[];energy=[]
    for i,pin in enumerate(ar['acts']):
     f=a/f'{i:02}.bf16';assert H(f)==pin and f.stat().st_size==16777216
     x=(np.fromfile(f,'<u2',count=1024*4096).astype('<u4')<<16).view('<f4').reshape(1024,4096)
     assert np.isfinite(x).all();w=np.sum(x.astype('f8')**2,0).reshape(128,32)
     pick=codec.choose(x)
     maps.append(pick);energy.append(np.take_along_axis(w,pick,axis=1).sum()/w.sum())
    v=np.array(maps);wire=codec.encode(v)
    assert np.array_equal(v,codec.decode(wire,(32,128,2))) and len(wire)==5120
    with open('lanes.bin','xb') as f:f.write(wire)
    with open('fit.json','x') as f:json.dump(dict(source=H(a/'result.json'),lanes=H(P('lanes.bin')),energy=np.mean(energy),scope=cg.name),f,sort_keys=True)

def screen():
    cg=cgroup(4);g=P(os.environ['G']);a=P(os.environ['A']);gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert H(g)=='5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32' and H(P('lanes.bin'))=='c4bf88207ee3b57edce243d7eaf3365c432bdef2bfc7e8356c420e1710fdfcbe' and H(a/'result.json')=='f235e3419fcbac1da8f0a4113c232875a8ab4ca9a9d5f5e304c5e7c1e3fa7ca5'
    pins=json.loads((a/'result.json').read_bytes())['acts'];lanes=(np.unpackbits(np.fromfile('lanes.bin','u1'),bitorder='little').reshape(-1,5)@(1<<np.arange(5,dtype='u1'))).reshape(32,128,2)
    ts={z.name:z for z in gguf.GGUFReader(str(g)).tensors};errs=np.zeros((3,32,2));checks=0;worst=0
    with gpu_lock(gpu),t.inference_mode():
     idle=check_idle(gpu);verify_cuda_mask(gpu);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
     cu=lambda x:t.from_numpy(x.copy()).cuda()
     for i in range(32):
      f=a/f'{i:02}.bf16';assert H(f)==pins[i];x=cu(np.fromfile(f,'<u2',offset=8388608).reshape(1024,4096)).view(t.bfloat16).float()
      flags=np.zeros((2,128,32),bool);flags[0,:,[0,16]]=True;np.put_along_axis(flags[1],lanes[i].astype('i8'),True,axis=1)
      flag=cu(flags.reshape(2,4096));assert int(flag.sum())==512
      for r,role in enumerate(('gate','up')):
       mat=ts[f'blk.{i}.ffn_{role}.weight'];assert mat.tensor_type.name=='Q4_K' and mat.data.shape==(14336,2304)
       result,rel,n=evaluate(mat,x,flag);errs[:,i,r]=result;worst=max(worst,rel);checks+=n
     np.save('errors.npy',errs)
     gain=100*(1-errs[2].sum(0)/errs[:2].sum(1));wins=(errs[2]<errs[:2].min(0)).sum(0);passed=bool((gain[0]>=10).all() and (gain[1]>=5).all() and (wins>=24).all())
     v=dict(errors=H(P('errors.npy')),fit=H(P('fit.json')),checks=checks,worst=worst,gain=gain.tolist(),wins=wins.tolist(),passed=passed,gpu=gpu,scope=cg.name)
     with open('screen.json','x') as f:json.dump(v,f,sort_keys=True)
     print(v,H(P('screen.json')))

def pack(ar):
    cg=cgroup(4);db=Banks();b=env('B');screen=json.loads(P('screen.json').read_bytes());assert ar in ('learned','fixed') and screen['passed'] and H(P('errors.npy'))==screen['errors'] and H(P('lanes.bin'))=='c4bf88207ee3b57edce243d7eaf3365c432bdef2bfc7e8356c420e1710fdfcbe'
    v=(np.unpackbits(np.fromfile('lanes.bin','u1'),bitorder='little').reshape(-1,5)@(1<<np.arange(5,dtype='u1'))).reshape(32,128,2)
    if ar=='fixed':v[:]=[0,16]
    sel=np.packbits((v.reshape(-1,1)>>np.arange(5,dtype='u1'))&1,bitorder='little').tobytes();assert len(sel)==5120
    p=P(ar);p.mkdir(mode=0o700);t=lambda z:hashlib.sha256(z).digest()
    with (b/'res.pack').open('rb') as src,(p/'mid.pack').open('xb') as m,(p/'tail.pack').open('xb') as f,(p/'mid.idx').open('xb') as ix,(p/'tail.idx').open('xb') as it:
     for i in range(32):
      lanes=v[i]
      for j in range(112):
       raw=src.read(262144);pc,cc,ph,ch,dep=struct.unpack_from('<II32s32s32s',db.ix[0],(112*i+j)*104)
       assert ph==dep and t(raw)==ch and db.crc(raw)==cc
       parts=[codec.split(digits(raw[k:k+131072]),lanes) for k in (0,131072)]
       z,y=[b''.join(a) for a in zip(*parts)];assert len(z)==139264 and len(y)==122880
       m.write(z);f.write(y);ix.write(struct.pack('<II32s32s32s',pc,db.crc(z),ph,t(z),ph));it.write(struct.pack('<I32s32s',db.crc(y),t(y),t(z)))
     assert not src.read(1)
    files={n:[(p/n).stat().st_size,H(p/n)] for n in ('mid.pack','tail.pack','mid.idx','tail.idx')}
    meta=json.dumps(dict(base=json.loads((b/'manifest.json').read_bytes())['files']['base.pack'],files=files,arm=ar,layout='pair-role-sign-protected-tail',source=H(b/'manifest.json')),sort_keys=True,separators=(',',':')).encode()
    cent=(b/'centers.f32').read_bytes();raw=struct.pack('<8sIII',b'HQLAN001',len(meta),len(cent),len(sel))+meta+cent+sel
    assert len(raw)<=8192
    with (p/'catalog.bin').open('xb') as cat:cat.write(raw.ljust(8192,b'\0'))
    print(ar,H(p/'catalog.bin'),len(raw),flush=True)

def verify(p):
    cg=cgroup(4);meta,sel=catalog(p);g=P(os.environ['G']);b=P(os.environ['B']);crc=native_checksum(os.environ['C']);dg=lambda v:hashlib.sha256(v).digest()
    assert H(g)=='5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32' and H(b/'base.pack')==meta['base'][1]
    for n,(size,h) in meta['files'].items():assert (p/n).stat().st_size==size and H(p/n)==h
    ts={v.name:v for v in gguf.GGUFReader(str(g)).tensors};ix=(p/'mid.idx').read_bytes();it=(p/'tail.idx').read_bytes();hashes=[];checks=0
    with ExitStack() as stack:
     bp,mp,tp=[stack.enter_context(f.open('rb')) for f in (b/'base.pack',p/'mid.pack',p/'tail.pack')]
     for i in range(32):
      flag=codec.mask(sel[i],4096);h=[hashlib.sha256(),hashlib.sha256()]
      for j in range(112):
       base,mid,tail=bp.read(327680),mp.read(139264),tp.read(122880)
       k=112*i+j;pc,mc,ph,mh,dep=struct.unpack_from('<II32s32s32s',ix,104*k);tc,th,parent=struct.unpack_from('<I32s32s',it,68*k)
       assert crc(base)==pc and dg(base)==dep==ph and crc(mid)==mc and dg(mid)==mh==parent and crc(tail)==tc and dg(tail)==th
       for r,n in enumerate(('gate','up')):
        bl=ts[f'blk.{i}.ffn_{n}.weight'].data[j*128:(j+1)*128].reshape(-1,144)
        q=((bl[:,16:].reshape(-1,4,1,32)>>np.array([0,4],'u1').reshape(1,1,2,1))&15).reshape(128,4096)
        old=base[163840*r:163840*(r+1)];assert old[:32768]==bl[:,:16].tobytes() and np.array_equal(digits(old[32768:]),q>>2)
        m=mid[69632*r:69632*(r+1)];y=tail[61440*r:61440*(r+1)]
        assert np.array_equal(codec.restore(m,y,sel[i],(128,4096)),q&3)
        qh=(q&14).astype('f4')+.5;qh[:,flag]=q[:,flag];sc,mn=Q4_K.get_scale_min(bl[:,4:16])
        step=bl[:,:2].copy().view('<f2').astype('f4')*sc;off=bl[:,2:4].copy().view('<f2').astype('f4')*mn
        h[r].update(step[:,:,None]*qh.reshape(-1,8,32)-off[:,:,None]);checks+=1
      hashes.append([z.hexdigest() for z in h])
     assert not any(f.read(1) for f in (bp,mp,tp))
    v=dict(catalog=H(p/'catalog.bin'),matrices=hashes,checks=checks,middle_cost=meta['base'][0]+meta['files']['mid.pack'][0]+len(ix)+8192,total=meta['base'][0]+sum(s[0] for s in meta['files'].values())+8192)
    with (p/'oracle.json').open('x') as f:json.dump(v,f,sort_keys=True)
    print(p,checks,v['middle_cost'],v['total'],H(p/'oracle.json'),flush=True)

def score(p):
    b=P(os.environ['B']);meta,sel=catalog(p);oracle=json.loads((p/'oracle.json').read_bytes())
    assert oracle['catalog']==H(p/'catalog.bin') and oracle['checks']==7168 and p.joinpath('tail.pack').is_char_device() and (b/'res.pack').is_char_device()
    assert H(b/'base.pack')==meta['base'][1] and H(p/'mid.idx')==meta['files']['mid.idx'][1] and H(p/'mid.pack')==meta['files']['mid.pack'][1]
    index=(p/'mid.idx').read_bytes();crc=native_checksum(os.environ['C']);dg=lambda v:hashlib.sha256(v).digest()
    rows=[];ready={}
    class LaneWeights(g.Weights):
     def tensor(self,n):
      if not n.endswith(('mlp.gate_proj','mlp.up_proj')):return super().tensor(n)
      i=int(n.split('.')[2]);r=int(n.endswith('up_proj'))
      if not ready:
       assert i==len(rows);w=t.empty((2,14336,4096),device='cuda');flag=t.tensor(codec.mask(sel[i],4096),device='cuda')
       for j in range(0,112,8):
        seq=112*i+j;P0=os.pread(bp.fileno(),327680*8,327680*seq);M0=os.pread(mp.fileno(),139264*8,139264*seq)
        assert len(P0)==327680*8 and len(M0)==139264*8
        for k in range(8):
         a=P0[k*327680:(k+1)*327680];m=M0[k*139264:(k+1)*139264];ac,mc,ah,mh,dep=struct.unpack_from('<II32s32s32s',index,104*(seq+k))
         assert crc(a)==ac and crc(m)==mc and dg(a)==dep==ah and dg(m)==mh
        z=weights(cu(P0),cu(M0),flag).reshape(8,2,128,4096)
        w[:,128*j:128*(j+8)].copy_(z.transpose(0,1).reshape(2,1024,4096))
       ready[0],ready[1]=w[0],w[1];rows.append([i,112*327680,112*139264,0])
      val=ready.pop(r);pin=hashlib.sha256(val.cpu().numpy()).hexdigest()
      assert pin==oracle['matrices'][i][r];self.audit[n]=['HQLAN001',i,r,pin];return val
    with gpu_lock(g.GPU),(b/'base.pack').open('rb') as bp,(p/'mid.pack').open('rb') as mp:
     with patch.object(g,'Weights',LaneWeights):g.run(SimpleNamespace(gguf=P(os.environ['G']),lib=P(os.environ['L']),inputs=P(os.environ['I']),out=P.cwd()))
    assert len(rows)==32 and not ready
    with open('reads.json','x') as f:json.dump(rows,f)

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires enabled assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    for fn in (fit,screen,pack,verify,score):
        cmd=commands.add_parser(fn.__name__)
        if fn is pack:
            cmd.add_argument("arm",choices=("learned","fixed"))
        elif fn in (verify,score):
            cmd.add_argument("arm",type=P)
    args=parser.parse_args()
    funcs={fn.__name__:fn for fn in (fit,screen,pack,verify,score)}
    funcs[args.command](*([args.arm] if hasattr(args,"arm") else []))
