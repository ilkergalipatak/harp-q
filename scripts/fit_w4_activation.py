"""Refit only T1; equal-size output frames reference the byte-identical sealed G0."""
import argparse
import ctypes as ct
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from audit_rank_budget import read
from audit_w2_first import BANK
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.ffn_floor import NAMES
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from harpq.w2_first import decode,source_names,size,wrap,unwrap
from harpq.w2_sparse import unpage
from harpq.w4_activation import FIT,feedback
from native_w2_first import SIDE
from qgroup_study import GPU,CRC,write

GRAM='a2819d075c121f5d2a3fca529c0e0a590c77d75f299998830ce49e7fcd666e3d'
ARMS=('uniform','diag','block')

def octets(bs):return torch.from_numpy(np.stack([np.frombuffer(b,'u1') for b in bs])).cuda()

def fit_chunk(w,bs,cs,exact,h,u,fn,check):
    r,c=w.shape;g=c//128;w=w.view(r,g,128);mag=w.abs();B=r//128
    base=octets(bs);child=octets(cs);shift=torch.tensor([0,2,4,6],device='cuda',dtype=torch.uint8)
    def digits(z):return ((z[:,-32*c:,None]>>shift)&3).reshape_as(w)
    def half(z,start):return z[:,start:start+2*c].contiguous().view(torch.float16).float().view(r,g,1)
    a=half(base,0);b=half(base,2*c);t=(a+b)*.5;orig=half(child,32);k0=digits(child);q=digits(base)
    cb=child[0,:32].contiguous().view(torch.float32).view(2,4)
    if not torch.all(child[:,:32]==child[0,:32]):raise ValueError('changed dictionary inside matrix')
    hi=(q&1)!=0;sg=torch.where(q>=2,-1.,1.);z=mag-t;live=hi&~exact
    mids=(cb[1,:3]+cb[1,1:])*.5
    def span(endpoint):return (endpoint-t).clamp_min(0)
    def decoded(endpoint,k):
        return sg*torch.where(hi,t+span(endpoint)*cb[1,k.long()],t*cb[0,k.long()])
    def fit(weight):
        best=orig;sel=k0;v=orig;idx=k0
        wt=weight*live;e=(z-span(v)*cb[1,idx.long()]);loss=(e.square()*wt).sum(-1,True)
        for _ in range(6):
            grid=cb[1,idx.long()];den=(wt*grid.square()).sum(-1,True)
            v=torch.where(den>0,t+((wt*grid*z).sum(-1,True)/den.clamp_min(1e-30)).clamp_min(0),v).half().float()
            width=span(v);idx=torch.where(hi,sum((mag>t+width*p).byte() for p in mids),k0)
            new=((z-width*cb[1,idx.long()]).square()*wt).sum(-1,True);take=new<loss
            best=torch.where(take,v,best);sel=torch.where(take,idx,sel);loss=torch.minimum(loss,new)
        return best,sel
    uniform=fit(1.);diag=fit(h.diagonal(dim1=-2,dim2=-1))
    v,k=diag;fb=torch.empty_like(q);width=span(v)
    rc=fn(*(z.data_ptr() for z in (w,q,t,width,cb,exact,u,fb)),r,c,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(f'feedback CUDA launch {rc}')
    if check:
        for ig in (0,g-1):
            levels=(sg[0,ig,:,None]*torch.where(hi[0,ig,:,None],t[0,ig]+width[0,ig]*cb[1],t[0,ig]*cb[0])).cpu().numpy()
            want=feedback(w[0,ig].cpu().numpy(),levels,h[ig].cpu().numpy(),exact[0,ig].cpu().numpy())
            if not np.array_equal(want,fb[0,ig].cpu().numpy()):raise ValueError('independent feedback oracle')
    opts=[(orig,k0),uniform,diag,(v,fb)]
    def measured(v,k):
        e=(w-decoded(v,k)).masked_fill(exact,0).transpose(0,1)
        return ((e@h)*e).sum(-1).transpose(0,1).clamp_min(0)[:,:,None]
    losses=[measured(v,k) for v,k in opts];choice=torch.cat(losses,-1).argmin(-1,keepdim=True)
    v,k=opts[0]
    for i,(alt,idx) in enumerate(opts[1:],1):v=torch.where(choice==i,alt,v);k=torch.where(choice==i,idx,k)
    actual=measured(v,k);totals=[x.sum(dtype=torch.float64).item() for x in [*losses,actual]]
    histogram=torch.bincount(choice.flatten(),minlength=4).cpu().tolist()
    buffers={}
    for name,(value,idx) in zip(ARMS,[uniform,diag,(v,k)],strict=True):
        codes=idx.view(B,-1,4);packed=(codes[:,:,0]|codes[:,:,1]<<2|codes[:,:,2]<<4|codes[:,:,3]<<6)
        chunks=torch.cat([child[:,:32],value.half().reshape(B,c).contiguous().view(torch.uint8),packed],1).cpu().numpy()
        buffers[name]=chunks
        if check:
            target=decoded(value,idx)[:128].reshape(128,c).cpu().numpy()
            if not np.array_equal(decode([bs[0],chunks[0].tobytes()],'t',c),target):raise ValueError('unpacked W4 differs')
    return buffers,totals,histogram

@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    doc=read(a.bank/'manifest.json',BANK)['matrices'];sd=read(a.side/'manifest.json',SIDE);gr=read(a.gram/'result.json',GRAM)
    if (set(doc)!=set(NAMES) or gr['fit']!=FIT or set(gr['grams'])!=set(doc) or sd['bank']!=BANK
            or sha256_file(a.lib)!=CRC or sha256_file(a.kernel)!=a.kernel_pin):raise ValueError('wrong source')
    dll=ct.CDLL(str(a.kernel));fn=dll.hq_aw4_feedback;fn.argtypes=[ct.c_void_p]*8+[ct.c_int,ct.c_int,ct.c_void_p];fn.restype=ct.c_int
    crc=native_checksum(a.lib);meta={}
    for arm in ARMS:(a.out/arm).mkdir()
    for file,(sz,pin) in SHARDS.items():
        path=a.model/file
        if path.stat().st_size!=sz or sha256_file(path)!=pin:raise ValueError('wrong shard')
        with safe_open(path,framework='pt',device='cpu') as shard:
            for n,key in source_names(shard.keys()):
                m=doc[n];r,c=m['shape'];src=shard.get_slice(key)
                if n in meta or src.get_shape()!=[r,c] or src.get_dtype()!='BF16':raise ValueError('wrong source matrix')
                gram=np.load(BytesIO(bound_bytes(a.gram/(n+'.npy'),gr['grams'][n],9<<20)),allow_pickle=False)
                if gram.shape!=(c//128,128,128) or gram.dtype!='f4' or not np.array_equal(gram,gram.transpose(0,2,1)):
                    raise ValueError('wrong Gram')
                h=torch.from_numpy(gram).cuda();h64=h.double();damp=h64.diagonal(dim1=-2,dim2=-1).mean(-1)[:,None,None]*.01
                inverse=torch.cholesky_inverse(torch.linalg.cholesky(h64+damp*torch.eye(128,device='cuda')))
                u=torch.linalg.cholesky(inverse).transpose(-2,-1);u=(u/u.diagonal(dim1=-2,dim2=-1)[:,:,None]).contiguous()
                loc=np.array([],dtype='i8');val=None
                if n.endswith('.down_proj'):
                    loc,words=unpage(bound_bytes(a.side/(n+'.top'),sd['matrices'][n]['top'],4096),n,BANK,r*c,'top')
                    loc=loc.astype('i8');val=(words.astype('u4')<<16).view('f4')
                hist=np.zeros(4,'i8');sums=np.zeros(5);hs={k:sha256() for k in ('g0','t1',*ARMS)}
                with ExitStack() as st:
                    ins={k:st.enter_context((a.bank/(n+'.'+k)).open('rb')) for k in ('g0','t1')}
                    outs={k:st.enter_context((a.out/k/(n+'.t1')).open('xb')) for k in ARMS}
                    for start in range(0,r,512):
                        bs=[];cs=[];parents=[]
                        for row in range(start,min(start+512,r),128):
                            parent=bytes(32)
                            for tag,dest in [('g0',bs),('t1',cs)]:
                                f=ins[tag].read(size(c,tag));hs[tag].update(f)
                                dest.append(unwrap(f,n,row,c,tag,parent,crc));parent=sha256(f).digest()
                                if tag=='g0':parents.append(parent)
                        w=src[start:start+512].cuda().float();ex=torch.zeros_like(w,dtype=torch.bool)
                        sel=(loc>=start*c)&(loc<(start+len(w))*c)
                        if sel.any():
                            off=torch.from_numpy(loc[sel]-start*c).cuda()
                            if not np.array_equal(w.flatten()[off].cpu().numpy(),val[sel]):raise ValueError('wrong exact value')
                            ex.view(-1)[off]=True
                        bufs,tot,ct0=fit_chunk(w,bs,cs,ex.view(len(w),c//128,128),h,u,fn,n in NAMES[:3] and start==0)
                        sums+=tot;hist+=ct0
                        for arm in ARMS:
                            for j,z in enumerate(bufs[arm]):
                                f=wrap(n,start+j*128,c,'t1',parents[j],z.tobytes(),crc);outs[arm].write(f);hs[arm].update(f)
                    if any(f.read(1) for f in ins.values()) or any(hs[k].hexdigest()!=m['sha'][k] for k in ins):raise ValueError('source frame identity')
                    if any(f.tell()!=m['sizes']['t1'] for f in outs.values()):raise ValueError('unequal framed size')
                meta[n]=dict(shape=[r,c],sha={k:v.hexdigest() for k,v in hs.items()},size=m['sizes']['t1'],loss=sums.tolist(),groups=hist.tolist())
                if len(meta)%6==0:print('fitted',len(meta),flush=True)
    if set(meta)!=set(NAMES):raise ValueError('incomplete bank')
    write(a.out/'manifest.json',dict(format='B1-T1-ACT-1',matrices=meta,base=BANK,side=SIDE,gram=GRAM,kernel=a.kernel_pin))
    write(a.out/'result.json',dict(manifest=sha256_file(a.out/'manifest.json'),scope=cg.name,gpu=GPU,idle=idle,
          host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('bank','side','gram','model','lib','kernel','out'):p.add_argument(n,type=Path)
    p.add_argument('kernel_pin');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
