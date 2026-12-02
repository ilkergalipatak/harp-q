"""Eight prespecified physical tiles from every real up/down matrix; no activation corpus."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from audit_ffn_floor import read
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.channel_bands import LEAF,band_part,open_band,split_bundle
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import MAPS,PACKED,decode_map
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from harpq.v4_prefix import decode_body,encode_tile,frame,gaussian_table,open_frame,open_table,table_frame,tile_coords
from harpq.w2_first import decode,length,unwrap
from harpq.w2_sparse import unpage
from native_w2_first import BANK,SIDE
from qgroup_study import CRC,GPU
from score_learned_bands import bases,dev
from v4_device import encode_device,decode_device


def original(stack,root):
    by={}
    for name,(sz,h) in SHARDS.items():
        path=root/name
        if path.stat().st_size!=sz or sha256_file(path)!=h:raise ValueError('changed BF16 shard')
        f=stack.enter_context(safe_open(path,framework='pt',device='cpu'))
        by.update({n:f for n in f.keys()})
    return by


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    if sha256_file(a.lib)!=CRC:raise ValueError('wrong CRC')
    crc=native_checksum(a.lib);raw=table_frame(gaussian_table());bid=sha256(raw).digest()
    with (a.out/'table.page').open('xb') as f:f.write(raw)
    table=open_table(raw);cb=dev(table.astype('f4'))
    maps=read(a.maps/'manifest.json',MAPS)['maps'];layers=read(a.bank/'catalog.json',PACKED,2<<20)['layers']
    sides=read(a.side/'manifest.json',SIDE)['matrices'];records={};identical=0
    with ExitStack() as st:
        by=original(st,a.model);sample=st.enter_context((a.out/'samples.frames').open('xb'))
        for i in range(32):
            cm=layers[str(i)];mn=f'L{i:02d}.coact';p=decode_map(bound_bytes(a.maps/mn,maps[mn],32768),i).astype('i8')
            up=f'model.layers.{i}.mlp.up_proj';down=up.replace('up_proj','down_proj')
            ix,wd=unpage(bound_bytes(a.side/(down+'.top'),sides[down]['top'],4096),down,BANK,4096*14336,'top')
            rr=ix//14336;cc=np.argsort(p)[ix%14336]
            with (a.bank/f'L{i:02d}.joint').open('rb') as joint:
                for role,n,r,c,end in [('up',up,14336,4096,2),('down',down,4096,14336,4)]:
                    parts,roots=bases((a.bank/(n+'.g0')).read_bytes(),n,c,cm[role],crc)
                    w=by[n+'.weight'].get_tensor(n+'.weight').cuda().float()
                    w=w.index_select(0 if role=='up' else 1,dev(p));rows=[]
                    for j,k in tile_coords(i,r//128,c//128):
                        g=j if role=='up' else k;joint.seek(4*g*LEAF)
                        blob=joint.read(4*LEAF);pins=cm['pages'][g]
                        if sha256(blob).hexdigest()!=pins[1]:raise ValueError('wrong old bundle')
                        frames=split_bundle(blob,pins[2:])
                        if role=='up':
                            ch=unwrap(frames[0],n,128*j,c,'t1',roots[j],crc)
                            v=[decode(t,'t',c)[:,128*k:128*k+128] for t in ([parts[j]],[parts[j],ch])]
                        else:
                            ds=[band_part(b,'g0',c,k) for b in parts];root=sha256(b''.join(ds)).digest();bs=[ds[j]]
                            if root.hex()!=pins[0]:raise ValueError('wrong G0 down column')
                            for h in range(1,4):
                                z=length(128,'t'+str(h));b=open_band(frames[h],n,k,h,root,32*z,crc)
                                bs.append(b[j*z:(j+1)*z]);root=sha256(frames[h]).digest()
                            v=[decode(bs[:h],'t',128) for h in range(1,5)]
                        x=w[128*j:128*j+128,128*k:128*k+128].contiguous()
                        gold=x.cpu().numpy();pred=torch.zeros_like(x);root=bid
                        old=[];new=[];pieces=[];test=np.zeros_like(gold)
                        for h in range(end):
                            b,term=encode_device(x-pred,cb,h)
                            if j==tile_coords(i,r//128,c//128)[0][0]:
                                # Count ties/different FP rounding; bound their distortion independently.
                                inp=(x-pred).cpu().numpy();ref=encode_tile(inp,table,h)
                                diff=np.linalg.norm(inp-decode_body(ref,128,128,table,h))
                                if np.linalg.norm(inp-term.cpu().numpy())>diff*1.0001+1e-9:raise ValueError('assignment oracle')
                                identical+=int(ref==b)
                            f=frame(n,j,k,h,bid,root,b,crc);sample.write(f)
                            z=open_frame(f,n,j,k,h,bid,root,len(b),crc);root=sha256(f).digest()
                            pred+=term;test+=decode_body(z,128,128,table,h)
                            if not torch.equal(decode_device(z,128,128,cb,h),term) or not np.array_equal(pred.cpu().numpy(),test):
                                raise ValueError('CPU/device prefix mismatch')
                            a0=(v[h]-gold).astype('f8');b0=(test-gold).astype('f8')
                            if role=='down':
                                m=(rr//128==j)&(cc//128==k);a0[rr[m]%128,cc[m]%128]=0;b0[rr[m]%128,cc[m]%128]=0
                            old.append(float((a0*a0).sum()));new.append(float((b0*b0).sum()));pieces.append(len(f))
                        rows.append(dict(tile=[j,k],old=old,new=new,frames=pieces))
                    records[n]=rows;del w
            print('verified actual tiles',i,flush=True)
    save(a.out/'result.json',dict(book=bid.hex(),samples=sha256_file(a.out/'samples.frames'),synthetic_seed=620512,
         records=records,matching_encodings_of_192=identical,bank=PACKED,gpu=GPU,idle=idle,scope=cg.name,
         events=(cg/'memory.events').read_text(),host_peak=int((cg/'memory.peak').read_text())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('model','bank','maps','side','lib','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
