"""Batch-one autoregressive witness. A physical worker cannot open any original up matrix."""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear
from transformers.cache_utils import DynamicCache
from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import frame,read_matrix
from harpq.anchor_shared import SHARED
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_spec import PROMPT_IDS
from harpq.mistral_packing import native_checksum
from harpq.qleaf import LeafIndex,open_pages,read_selected
from harpq.qswap import MAP,choose_layers
from anchor_device import attach_shared
from qgroup_study import MANIFEST,CRC,GPU,write
from qlang_model import PacketLinear
from qswap_model import Trade

PACKAGE="e0aacf6ee07ea5d4420bba757fe930653e386ad7c5de2a92fdd48efc9f4cfce0"
PROBE="d431e6853e8b93caf55a77fa0145720bc3adcd6eaf3b6a981f049910b6c7d9f8"


class Physical(Trade):
    def prepare(self,a,k):
        self.group=a.group
        package=json.loads(bound_bytes(self.group/"result.json",PACKAGE,1<<20))
        if package["map"]!=MAP or package["manifest"]!=MANIFEST:raise ValueError("unbound package")
        self.groups=package["matrices"];self.catalogs={}
        for n,m in self.groups.items():
            t=bound_bytes(self.group/(n+".table"),m["catalog"],m["table_bytes"])
            self.catalogs[n]=LeafIndex(t,m["catalog"],n,MAP,14336)
        if len(self.catalogs)!=32:raise ValueError("incomplete catalog")
        self.alloc=torch.empty(k*4096+4095,dtype=torch.uint8,pin_memory=True)
        start=(-self.alloc.data_ptr())%4096
        self.host=self.alloc[start:start+k*4096];self.device=torch.empty_like(self.host,device="cuda")
        if not self.host.is_pinned() or self.host.data_ptr()%4096:raise ValueError("host alignment")

    def linear(self,n,x,arm):
        if not n.endswith(".up_proj"):return super().linear(n,x,arm)
        i=int(n.split(".")[2]);p=self.maps[i][0]
        if self.gate is None or self.gate[0]!=i or x.shape!=(1,1,4096):raise ValueError("invalid gate")
        g=self.gate[1];self.gate=None
        perm=torch.from_numpy(p.astype("int64")).cuda()
        scores=g.double().square().index_select(-1,perm).view(3584,4).sum(-1)
        ranked=scores.argsort(descending=True,stable=True)[:self.pages]
        raw=ranked.cpu().numpy().astype("<u2")
        self.selections[i]=dict(pages=len(raw),hash=sha256(raw.tobytes()).hexdigest())
        ix=ranked.sort().values;ids=ix.cpu().numpy()
        dense=torch.empty((14336,4096),device="cuda")
        hi=torch.empty((14336,1024),dtype=torch.uint8,device="cuda");lo=torch.empty_like(hi)
        scales=torch.empty((14336,32),device="cuda");parents=[]
        for r,parts,cost in read_matrix(self.group,n,self.groups[n],2,self.crc):
            if len(parts)!=2:raise ValueError("missing W4 parent")
            self.read+=cost;h=bytes(32)
            for stage,b in enumerate(parts):h=sha256(frame(n,r,4096,stage,h,b,self.crc)).digest()
            parents.append(h);sl=slice(r,r+128)
            def host(v,dtype):return torch.from_numpy(np.frombuffer(v,dtype).copy()).reshape(128,-1)
            scales[sl].copy_(host(parts[0][:8192],"<f2"))
            hi[sl].copy_(host(parts[0][8192:],"u1"));lo[sl].copy_(host(parts[1],"u1"))
            dense.index_copy_(0,perm[sl],PacketLinear.expand(self,parts,4096))
        fd=open_pages(self.group/(n+".pages"),3584)
        if fd is None:raise ValueError("missing scored refinement")
        try:
            if not fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_DIRECT:raise ValueError("not direct")
            calls=read_selected(fd,memoryview(self.host.numpy()),ids,self.catalogs[n],parents,self.crc)
        finally:os.close(fd)
        self.device.copy_(self.host,non_blocking=True)
        rr=(4*ix[:,None]+torch.arange(4,device="cuda")).flatten()
        def unpack(b):return ((b[...,None]>>self.shifts)&3).reshape(-1,4096)
        h=unpack(hi[rr]);low=unpack(lo[rr]);z=unpack(self.device.view(-1,1024)).to(torch.int8)
        val=((h&1)*4+low).float()+torch.where(z>=2,z-4,z).float()/4
        refined=torch.where(h>=2,-1.,1.)*val*scales[rr].repeat_interleave(128,1)
        dense.index_copy_(0,perm[rr],refined)
        self.wire[i]=dict(calls=calls,read=self.host.numel(),h2d=self.device.numel(),
                          extents=1+int(np.count_nonzero(np.diff(ids)!=1)),parents=len(parents))
        return linear(x,dense)


@torch.inference_mode()
def run(a):
    idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    fit=json.loads(bound_bytes(a.fit,PROBE,1<<20));chosen=choose_layers(fit["control"],fit["probes"])
    if chosen!=fit["layers"] or sha256_file(a.crc)!=CRC:raise ValueError("policy binding")
    index=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20))["matrices"]
    physical=a.mode=="physical";k,layers=(472,chosen) if a.arm=="swap" else (924,[])
    if a.source.exists() or not hasattr(os,"preadv"):raise ValueError("unsafe visibility or platform")
    if physical:
        for n in index:
            if n.endswith(".up_proj") and any((a.packs/(n+"."+str(d))).exists() for d in range(4)):raise ValueError("original up visible")
            if n.endswith(".down_proj") and int(n.split(".")[2]) not in layers and (a.packs/(n+".3")).exists():
                raise ValueError("unbought down visible")
    elif a.group.exists():raise ValueError("dense witness can see packed choices")
    e=(Physical if physical else Trade)(a.packs,index,native_checksum(a.crc))
    with np.load(BytesIO(bound_bytes(a.maps,MAP,2<<20)),allow_pickle=False) as z:e.maps=dict(enumerate(zip(z["p"],z["s"])))
    if physical:e.prepare(a,k)
    net,state,order,_,shared=attach_shared(a.shared,index,e)
    cache=DynamicCache();prompt=list(PROMPT_IDS);pred=[];steps=[];logits=[]
    for j in range(6):
        token=prompt[j] if j<len(prompt) else pred[-1];e.plan(False,k,layers);e.wire={}
        state.prefix=a.arm;state.names.clear()
        y=net(input_ids=torch.tensor([[token]],device="cuda"),past_key_values=cache,use_cache=True)
        arrays=(*cache.key_cache,*cache.value_cache)
        scores=y.logits[0,0].cpu().numpy().copy()
        if (state.names!=order or y.past_key_values is not cache or len(arrays)!=64 or
            any(not t.is_cuda or t.shape!=(1,8,j+1,128) for t in arrays) or not np.isfinite(scores).all()
            or scores.shape!=(32000,) or set(e.selections)!=set(range(32))):raise ValueError("incomplete decode")
        base=sum(sum(m["size"][:2 if physical and n.endswith(".up_proj") else e.requested_depth(n)]) for n,m in index.items())
        if e.read!=base or physical and (set(e.wire)!=set(range(32)) or any(v["read"]!=4096*k or
            v["h2d"]!=v["read"] or v["calls"]!=v["extents"] or v["parents"]!=112 for v in e.wire.values())):
            raise ValueError("projection/page traffic")
        pred.append(int(scores.argmax()));logits.append(scores)
        steps.append(dict(input=token,next=pred[-1],kv_bytes=sum(t.numel()*t.element_size() for t in arrays),
                          regular_bytes=e.read,choices=e.selections,pages=e.wire))
        print(j,token,pred[-1],flush=True)
    path=a.out/"logits.npy"
    with path.open("xb") as f:np.save(f,np.stack(logits),allow_pickle=False)
    write(a.out/"result.json",dict(mode=a.mode,arm=a.arm,gpu=GPU,idle=idle,layers=layers,steps=steps,
          manifest=MANIFEST,map=MAP,probe=PROBE,package=PACKAGE if physical else None,logits=sha256_file(path),
          shared_manifest=SHARED,shared_gpu=shared,peak_reserved=torch.cuda.max_memory_reserved()))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("mode",choices=("dense","physical"));p.add_argument("arm",choices=("old","swap"))
    for k in ("source","packs","group","shared","maps","fit","crc","out"):p.add_argument(k,type=Path)
    with wsl.gpu_lock(GPU):run(p.parse_args())
