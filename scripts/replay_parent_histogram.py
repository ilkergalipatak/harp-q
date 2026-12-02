"""WSL-only FP32 replay; run in a private study directory containing the fitted histogram screen."""
import argparse
import os
from pathlib import Path


def replay(B,G,M):
    from pathlib import Path as P
    import json,numpy as np,torch as t,sys,os,hashlib,struct,gguf
    from gguf.quants import Q4_K
    from harpq.integrity import sha256_file as H
    from harpq.mixtral_wsl import check_idle,verify_cuda_mask
    from budget_scope import cgroup
    if any(P(n).exists() for n in ('gpu.json','gpu.npy')):
        raise FileExistsError("replay in a fresh output copy; preserve sealed receipts")
    cg=cgroup(4);gpu=os.environ['CUDA_VISIBLE_DEVICES'];idle=check_idle(gpu);verify_cuda_mask(gpu)
    assert H(G)=='5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32' and H(P('screen.json'))=='3d96f223a98e0de93d2b410fcf036626e83ce4900c3716a697ef248d06f3a259'
    f=json.loads((B/'manifest.json').read_bytes())['files'];assert all(H(B/k)==p for k,(n,p) in f.items());meta=json.loads(P('screen.json').read_bytes())
    assert H(P('table.f16'))==meta['table'] and H(M)==json.loads(P('scan.json').read_bytes())['mask']
    ts={x.name:x for x in gguf.GGUFReader(str(G)).tensors};mask=np.unpackbits(np.fromfile(M,'u1'),bitorder='little').reshape(32,112);cu=lambda x:t.from_numpy(x.copy()).cuda()
    tab=cu(np.fromfile('table.f16','<f2').reshape(32,2,96)).float();old=cu(np.fromfile(B/'centers.f32','<f4').reshape(32,2,4))
    def digit(b):
     u=cu(np.frombuffer(b,'u1').reshape(-1,64));u=t.stack([u&51,(u>>2)&51],-1).reshape(-1,4,32)
     return t.stack([u&3,(u>>4)&3],2).reshape(-1,32).long()
    errs=np.zeros((2,2,32,2));exact=0;cuts=t.tensor([1,2,4,6,9,13,20],device='cuda')
    with (B/'base.pack').open('rb') as bp,(B/'res.pack').open('rb') as cp:
     for i in range(32):
      for j in range(1,112,2):
       n=i*112+j;p=os.pread(bp.fileno(),327680,n*327680);c=os.pread(cp.fileno(),262144,n*262144)
       for r,name in enumerate(('gate','up')):
        a=p[r*163840:(r+1)*163840];md=np.frombuffer(a[:32768],'u1').reshape(-1,16);sc,mn=Q4_K.get_scale_min(md[:,4:]);s=cu((md[:,:2].copy().view('<f2').astype('f4')*sc).reshape(-1,1));m=cu((md[:,2:4].copy().view('<f2').astype('f4')*mn).reshape(-1,1))
        h=digit(a[32768:]);cnt=t.stack([(h==k).sum(1) for k in range(4)],1);v=h.sum(1,True);ix=24*h+3*t.bucketize(cnt,cuts).gather(1,h)+(v>=44).long()+(v>=53).long()
        w=s*(4*h+tab[i,r][ix])-m;b=s*(4*h+old[i,r][h])-m
        y=s*(4*h+digit(c[r*131072:(r+1)*131072]))-m
        if j==1:
         src=ts[f'blk.{i}.ffn_{name}.weight'].data[128*j:128*(j+1)].reshape(-1,144)
         assert np.array_equal(Q4_K.dequantize_blocks(src).reshape(-1,32),y.cpu().numpy());exact+=1
        er=np.array([((v.double()-y)**2).sum().item() for v in (b,w)]);errs[0,:,i,r]+=er
        if not mask[i,j]:errs[1,:,i,r]+=er
      print(i,flush=True)
    np.save('gpu.npy',errs);ref=np.load('errors.npy')[:,[0,2]];rel=float(np.max(abs(errs/ref-1)));assert exact==64 and rel<1e-6
    with open('gpu.json','x') as f:json.dump(dict(raw=H(P('gpu.npy')),screen=H(P('screen.json')),exact=exact,rel=rel,gpu=gpu,idle=idle,scope=cg.name,host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()),f,sort_keys=True)

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions enabled")
    from harpq.mixtral_wsl import gpu_lock
    from qgroup_study import GPU
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank","gguf","stride"):
        parser.add_argument(name,type=Path)
    a = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU:
        raise RuntimeError("use the registered GPU UUID")
    with gpu_lock(GPU):
        replay(a.bank,a.gguf,a.stride)
