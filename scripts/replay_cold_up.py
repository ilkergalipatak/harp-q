"""Physical W2/W4 up-row replay. Two fixed token coordinates, not a serving timer."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from audit_ffn_floor import read
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.channel_bands import LEAF
from harpq.cold_up_groups import BODY,FRAME,PROBES,keep_for,spans,parent_body
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.qsmall import admission_limits
from harpq.v4_frame_store import PAYLOAD
from harpq.v4_prefix import BOOK,open_frame,open_table
from qgroup_study import GPU,CRC
from replay_channel_bands import direct

SOURCE='d7e1020ab522eec2a1b69c567c9d4ca138346ae0ec963d6e9348bd04d6f2fdec'


def terms(raw,cb,stage):
    g=128 if stage else 64;count=128*4096//g
    sc=raw[:,:2*count].contiguous().view(torch.float16).float().reshape(len(raw),-1,g//g)
    flat=cb[raw[:,2*count:].long()].reshape(len(raw),count,g)*sc
    return flat.reshape(-1,128,4096)


@torch.inference_mode()
def run(a):
    cg=cgroup(a.gib);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    cap=admission_limits(a.gib)[2]
    torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    if sha256_file(a.lib)!=CRC:raise ValueError('wrong CRC')
    crc=native_checksum(a.lib);book=bytes.fromhex(BOOK);r=read(a.screen/'result.json',SOURCE,2<<20)
    if sha256_file(a.screen/'witness.npz')!=r['witness']:raise ValueError('wrong replay probes')
    cat=read(a.bank/'catalog.json',VBANK,2<<20)['layers'];raw,table_read=direct(a.bank/'table.page',0,4096,4096)
    if sha256(raw).digest()!=book:raise ValueError('wrong table')
    cb=torch.from_numpy(open_table(raw).astype('f4')).cuda()
    roots={};cache={};setup=0
    for i in range(32):
        n=f'model.layers.{i}.mlp.up_proj';p=a.bank/(n+'.g0')
        raw,b=direct(p,0,112*FRAME,112*FRAME);setup+=b
        if sha256(raw).hexdigest()!=cat[str(i)]['up']:raise ValueError('wrong outer index')
        if a.gib==4 or i==0:cache[i]=np.empty((112,BODY),'u1')
        roots[i]=[]
        for k in range(112):
            f=raw[k*FRAME:(k+1)*FRAME];pin=sha256(f).digest();body=parent_body(n,k,f,pin,crc);roots[i].append(pin)
            if i in cache:cache[i][k]=np.frombuffer(body,'u1')
    del raw
    host=torch.empty((112,BODY),dtype=torch.uint8,pin_memory=True);dev=torch.empty_like(host,device='cuda')
    aux=torch.empty((20,PAYLOAD),dtype=torch.uint8,pin_memory=True);child=torch.empty_like(aux,device='cuda')
    tx=host.numpy();ta=aux.numpy();records=[];outputs={};worst=0.
    with np.load(a.screen/'witness.npz',allow_pickle=False) as w:
        for j in range(len(PROBES)):
            for skip in ((0,16) if j==0 else (16,0)):
                for i in range(32):
                    pre=f'P{i}_s{skip}_{j}_';gate=w[pre+'gate'].reshape(112,128)
                    ids=keep_for(gate,skip);active=w[pre+'mask']
                    if np.flatnonzero(active).tolist()!=ids:raise ValueError('wrong causal mask')
                    paid=np.argsort(-np.square(gate.astype('f8')).sum(1),kind='stable')[:20].tolist()
                    n=f'model.layers.{i}.mlp.up_proj';rows=spans(ids);charged=0;pos=0;plan=[]
                    if i in cache:np.take(cache[i],ids,axis=0,out=tx[:len(ids)])
                    else:
                        for lo,count in rows:
                            raw,b=direct(a.bank/(n+'.g0'),lo*FRAME,count*FRAME,112*FRAME)
                            charged+=b;plan.append([lo,count,b])
                            for idx in range(count):
                                k=lo+idx;f=raw[idx*FRAME:(idx+1)*FRAME]
                                tx[pos]=np.frombuffer(parent_body(n,k,f,roots[i][k],crc),'u1');pos+=1
                        if pos!=len(ids):raise ValueError('short parent stage')
                    dev[:len(ids)].copy_(host[:len(ids)]);h2d=dev[:len(ids)].numel()
                    opt=0
                    for ix,k in enumerate(paid):
                        f,b=direct(a.bank/f'L{i:02d}.joint',4*k*LEAF,LEAF,448*LEAF);opt+=b
                        if k not in ids or sha256(f).hexdigest()!=cat[str(i)]['pages'][k][2]:raise ValueError('orphan W4')
                        body=open_frame(f,n,128*k,0,1,book,roots[i][k],PAYLOAD,crc)
                        ta[ix]=np.frombuffer(body,'u1')
                    child.copy_(aux);x=torch.from_numpy(w[pre+'x']).cuda()
                    base=np.zeros((112,128),'f4');y=base.copy()
                    for lo in range(0,len(ids),4):
                        sub=ids[lo:lo+4];weights=terms(dev[lo:lo+len(sub)],cb,0)
                        base[sub]=(weights@x).cpu().numpy()
                        for ix,k in enumerate(sub):
                            if k in paid:
                                t=paid.index(k);weights[ix]+=terms(child[t:t+1],cb,1)[0]
                        y[sub]=(weights@x).cpu().numpy()
                    for actual,ref in ((base[ids],w[pre+'base'].reshape(112,128)[ids]),(y,w[pre+'up'].reshape(112,128))):
                        err=float(np.linalg.norm((actual-ref).astype('f8'))/max(1e-12,np.linalg.norm(ref.astype('f8'))))
                        if not np.isfinite(err) or err>3e-5:raise ValueError('CUDA output mismatch')
                        worst=max(worst,err)
                    outputs[pre+'up']=y
                    records.append(dict(j=j,skip=skip,i=i,kept=ids,paid=paid,reads=plan,guest=charged,h2d=h2d,
                                        optional_guest=opt,optional_h2d=child.numel()))
    with (a.out/'up.npz').open('xb') as f:np.savez_compressed(f,**outputs)
    save(a.out/'result.json',dict(gpu=GPU,idle=idle,scope=cg.name,gib=a.gib,cap=cap,gpu_peak=torch.cuda.max_memory_reserved(),
         host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text(),source=SOURCE,
         bank=VBANK,setup_guest=setup,table_guest=table_read,resident=sum(v.nbytes for v in cache.values()),
         root_payload=112*32*32,records=records,outputs=sha256_file(a.out/'up.npz'),max_relative=worst))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('screen','bank','lib','out'):p.add_argument(n,type=Path)
    p.add_argument('gib',type=int,choices=[2,4]);a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
