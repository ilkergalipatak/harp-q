"""Offline B1 builder, GPU 0, no text. Only the primary T requires four saved stages."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.ffn_floor import NAMES
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from harpq.w2_first import TAGS,encode,table,wrap,source_names
from qgroup_study import CRC,GPU,write

ORDER=('s0','s1','g0','g1','t1','t2','t3')

def octets(x,B):return x.contiguous().view(torch.uint8).cpu().numpy().reshape(B,-1)
def digits(k,B):
    q=k.to(torch.uint8).reshape(B,-1,4)
    return (q[:,:,0]|(q[:,:,1]<<2)|(q[:,:,2]<<4)|(q[:,:,3]<<6)).cpu().numpy()

def batch(x,cbs):
    B=x.shape[0]//128;v=x.reshape(-1,128);m=v.abs();tot=m.sum(1,True,dtype=torch.float64)
    scale=(tot/(128*1.5)).float()
    for _ in range(8):
        hi=m>2*scale;cnt=hi.sum(1,True);sm=(m*hi).sum(1,True,dtype=torch.float64)
        scale=((tot+2*sm)/(128+8*cnt)).float()
    sign=(v<0)|torch.signbit(v);out={};errors={}
    for mode in ('s','g','t'):
        if mode=='s':
            a=scale.half().float();b=3*a
        elif mode=='g':
            a,b=scale,3*scale
            for _ in range(8):
                hi=m>(a+b)*.5;cnt=hi.sum(1,True);sm=(m*hi).sum(1,True,dtype=torch.float64)
                a=torch.where(cnt<128,(tot-sm)/(128-cnt).clamp_min(1),a).float()
                b=torch.where(cnt>0,sm/cnt.clamp_min(1),b).float()
            a,b=a.half().float(),b.half().float()
        t=(a+b)*.5;hi=m>t
        if mode!='t':
            head=[octets(a.half(),B)]
            if mode=='g':head.append(octets(b.half(),B))
            out[mode+'0']=np.concatenate([*head,digits(sign.byte()*2+hi,B)],axis=1)
            y=torch.where(sign,-1.,1.)*torch.where(hi,b,a)
            errors[mode+'0']=(v-y).square().sum(dtype=torch.float64).item()
        cb=cbs[mode];mid=(cb[:,:-1]+cb[:,1:])*.5;mx=m.amax(1,True).half().float()
        span=(mx-t).clamp_min(0) if mode=='t' else b-t
        k=sum(torch.where(hi,m>t+span*mid[1,i],m>t*mid[0,i]).byte() for i in range(3))
        # tiny dictionary is repeated inside every independently readable refinement.
        header=[np.broadcast_to(octets(cb,1),(B,32))]
        if mode=='t':header.append(octets(mx.half(),B))
        out[mode+'1']=np.concatenate([*header,digits(k,B)],axis=1)
        y=torch.where(sign,-1.,1.)*torch.where(hi,t+span*cb[1,k.long()],t*cb[0,k.long()])
        errors[mode+'1']=(v-y).square().sum(dtype=torch.float64).item()
        if mode=='t':
            for j in (2,3):
                e=v-y;lo=e.amin(1,True);up=e.amax(1,True);ss=(torch.where(-lo>up,lo,up)*.5).half()
                z=torch.round(e/torch.where(ss!=0,ss,1).float()).clamp(-1,2)
                out['t'+str(j)]=np.concatenate((octets(ss,B),digits(z+1,B)),axis=1)
                y+=ss.float()*z;errors['t'+str(j)]=(v-y).square().sum(dtype=torch.float64).item()
    return out,errors

@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);crc=native_checksum(a.lib);mats={};pins={}
    if sha256_file(a.lib)!=CRC:raise ValueError('wrong CRC')
    for file,(sz,pin) in SHARDS.items():
        path=a.model/file
        if path.stat().st_size!=sz or sha256_file(path)!=pin:raise ValueError('wrong original checkpoint')
        pins[file]=pin
        with safe_open(path,framework='pt',device='cpu') as data:
            for n,key in source_names(data.keys()):
                raw=data.get_slice(key);r,c=raw.get_shape()
                if raw.get_dtype()!='BF16' or sorted((r,c))!=[4096,14336] or n in mats:raise ValueError('wrong source')
                sample=np.concatenate([raw[h:h+128].float().numpy().reshape(-1,128)[::16].copy() for h in (0,(r//256)*128)])
                cb={mode:table(sample,mode) for mode in TAGS};gpu={k:torch.from_numpy(v).cuda() for k,v in cb.items()}
                dig={k:sha256() for k in ORDER};amount=dict.fromkeys(ORDER,0);errors=dict.fromkeys(ORDER,0.)
                with ExitStack() as st:
                    fs={k:st.enter_context((a.out/(n+'.'+k)).open('xb')) for k in ORDER}
                    for start in range(0,r,1024):
                        x=raw[start:start+1024].cuda().float();out,err=batch(x,gpu)
                        for k in ORDER:errors[k]+=err[k]
                        if start==0 and n in NAMES[:3]:
                            initial=x[:128].cpu().numpy()
                            for mode in TAGS:
                                cpu=encode(initial,mode,cb[mode])
                                if any(out[k][0].tobytes()!=z for k,z in zip(TAGS[mode],cpu,strict=True)):
                                    raise ValueError('GPU encoder differs from NumPy: '+n+' '+mode)
                        for j in range(len(x)//128):
                            parents={0:bytes(32)}
                            for tag in ORDER:
                                ancestor={'s0':0,'s1':'s0','g0':0,'g1':'g0','t1':'g0','t2':'t1','t3':'t2'}[tag]
                                f=wrap(n,start+j*128,c,tag,parents[ancestor],out[tag][j].tobytes(),crc)
                                fs[tag].write(f);dig[tag].update(f);parents[tag]=sha256(f).digest();amount[tag]+=len(f)
                mats[n]=dict(shape=[r,c],sizes=amount,sha={k:h.hexdigest() for k,h in dig.items()},sse=errors,
                             tables={k:v.tolist() for k,v in cb.items()})
                if n.endswith('down_proj'):print('packed',len(mats),'matrices',n,flush=True)
    if set(mats)!=set(NAMES):raise ValueError('missing FFN matrix')
    write(a.out/'manifest.json',dict(format='HQBF0001',shards=pins,matrices=mats))
    write(a.out/'build.json',dict(manifest=sha256_file(a.out/'manifest.json'),idle=idle,gpu=GPU,scope=cg.name,
          host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('model','lib','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
