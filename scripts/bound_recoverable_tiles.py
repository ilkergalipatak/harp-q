"""Measure the weight-space oracle only. Run in an empty directory: BANK STRIDE HISTOGRAM_STUDY."""
from pathlib import Path as P
import sys, json, os, hashlib
import numpy as np
import torch as t
from gguf.quants import Q4_K
from budget_scope import cgroup
from harpq.integrity import sha256_file as H
from harpq.mixtral_wsl import gpu_lock,check_idle,verify_cuda_mask
def main(B,M,S):
 if any(P(n).exists() for n in ('error.npy','static.npy','result.json')):
  raise FileExistsError("start with an empty private output directory")
 cg=cgroup(4); gpu=os.environ['CUDA_VISIBLE_DEVICES']
 assert gpu=='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'
 assert H(B/'manifest.json')=='142c258be1685566ad3aec91564512a775f212a294cfee865819b2d749e7eb3c'
 assert H(M)=='d000aa0ddf616380a1e45544712b58dab3533e3cfb12354354ab7630036f0d62' and H(S/'errors.npy')=='e35d6fd39e2596546bac61182c28c1aa60b396a0d6aa525d0e271c716d9ea64b'
 f=json.loads((B/'manifest.json').read_bytes())['files']
 assert all((B/n).stat().st_size==v[0] and H(B/n)==v[1] for n,v in f.items())
 idle=check_idle(gpu);verify_cuda_mask(gpu)
 mask=np.unpackbits(np.fromfile(M,'u1'),bitorder='little').reshape(32,112).astype(bool)
 mu=t.tensor(np.fromfile(B/'centers.f32','<f4').reshape(32,2,4),device='cuda',dtype=t.float64)
 err=np.zeros((32,112,32,2));static=np.zeros_like(err)
 def digit(b):
  u=t.tensor(np.frombuffer(b,'u1').copy(),device='cuda').reshape(-1,64)
  u=t.stack([u&51,(u>>2)&51],-1).reshape(-1,4,32)
  return t.stack([u&3,(u>>4)&3],2).reshape(-1,32).long()
 with (B/'base.pack').open('rb') as bp,(B/'res.pack').open('rb') as cp:
  for i in range(32):
   for j in range(112):
    p=bp.read(327680);c=cp.read(262144);assert len(p)==327680 and len(c)==262144
    for r in (0,1):
     a=p[163840*r:163840*(r+1)];z=np.frombuffer(a[:32768],'u1').reshape(-1,16)
     sc,_=Q4_K.get_scale_min(z[:,4:])
     s=t.tensor((z[:,:2].copy().view('<f2').astype('f4')*sc).reshape(-1,1),device='cuda',dtype=t.float64)
     h=digit(a[32768:]);l=digit(c[131072*r:131072*(r+1)])
     err[i,j,:,r]=((s*(l-mu[i,r][h]))**2).reshape(128,32,128).sum((0,2)).cpu().numpy()
     static[i,j,:,r]=(s.square()*.25).reshape(128,32,4).sum((0,2)).cpu().numpy()*32
  assert not bp.read(1) and not cp.read(1)
 assert np.isfinite(err).all() and np.isfinite(static).all() and (err>0).all()
 odd=(np.arange(112)%2==1)[None,:,None,None]
 ref=np.load(S/'errors.npy')[:,0]
 ck=np.array([(err*odd).sum((1,2)),(err*odd*(~mask)[:,:,None,None]).sum((1,2))])
 assert np.allclose(ck,ref,rtol=2e-11,atol=1e-13)
 held=static[:,1::2].sum((0,1,2));assert np.allclose(held,[208.52326,169.87551],atol=.00001,rtol=0)
 np.save('error.npy',err);np.save('static.npy',static)
 from harpq.residual_tile_bound import optimum
 tar=static.sum((0,1,2));budget=1673914919;parent=1174405120;out={}
 for key,paired in [('paired',True),('independent',False)]:
  trial=optimum(err,tar.sum(),budget,parent,4096,paired)
  trial['relative_pct']=float(100*(sum(trial['remaining'])/tar.sum()-1));out[key]=trial
 out.update(static=tar.tolist(),source=H(B/'manifest.json'),counts=[32,112,32,2],array=H(P('error.npy')),static_array=H(P('static.npy')),scope=cg.name,peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text(),gpu=gpu)
 with open('result.json','x') as f:json.dump(out,f,sort_keys=True)
 print(json.dumps({k:out[k] for k in ('paired','independent','static')}));print('seal',H(P('result.json')))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('verification requires assertions')
 with gpu_lock(os.environ['CUDA_VISIBLE_DEVICES']):main(*map(P,sys.argv[1:]))
