"""Convert the two original shards into immutable, independently purchased 2-bit units."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from audit_ffn_floor import read
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.channel_bands import LEAF
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import MAPS,decode_map
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from harpq.v4_prefix import BOOK,column_body,decode_body,frame,open_frame,open_table
from preflight_v4 import original
from qgroup_study import CRC,GPU
from score_learned_bands import dev
from v4_device import encode_device
from harpq import w2_trellis as tc
from w2_trellis_device import encode as encode_trellis

@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    if sha256_file(a.lib)!=CRC:raise ValueError('CRC')
    crc=native_checksum(a.lib);raw=bound_bytes(a.table,BOOK,4096);cb=open_table(raw)
    trellis=getattr(a,'trellis',False);fmt='HQTCBANK1' if trellis else 'HQV4BANK1'
    if trellis:raw=tc.descriptor(raw)
    book=sha256(raw).digest()
    if book.hex()!=(tc.BOOK if trellis else BOOK):raise ValueError('codec descriptor mismatch')
    with (a.out/'table.page').open('xb') as f:f.write(raw)
    table=dev(cb.astype('f4'));maps=read(a.maps/'manifest.json',MAPS)['maps'];layers={}
    if trellis:books=tc.books(cb);dual=dev(books)
    with ExitStack() as st:
        by=original(st,a.model)
        for i in range(32):
            name=f'L{i:02d}.coact';p=dev(decode_map(bound_bytes(a.maps/name,maps[name],32768),i).astype('i8'))
            cm={'map':maps[name]};up_leaves=[];cols=[[bytearray() for _ in range(112)] for _ in range(4)]
            for role,r,c,end in [('up',14336,4096,2),('down',4096,14336,4)]:
                n=f'model.layers.{i}.mlp.{role}_proj';key=n+'.weight'
                raw=by[key].get_tensor(key)
                if raw.shape!=(r,c) or raw.dtype!=torch.bfloat16:raise ValueError('source geometry')
                w=raw.cuda().float().index_select(0 if role=='up' else 1,p);del raw
                path=a.out/(n+'.g0')
                with path.open('xb') as base:
                    for start in range(0,r,128):
                        x=w[start:start+128];acc=torch.zeros_like(x);root=book
                        for j in range(end):
                            body,term=encode_trellis(x-acc,dual) if trellis and j==0 else encode_device(x-acc,table,j)
                            acc+=term
                            if j==0 or role=='up':
                                f=frame(n,start,0,j,book,root,body,crc);root=sha256(f).digest()
                                if j==0:base.write(f)
                                else:up_leaves.append(f)
                            if role=='down':
                                for k,v in enumerate(cols[j]):v.extend(column_body(body,128,c,k,j))
                            if start==0:
                                ref=tc.decode(body,128,c,books) if trellis and j==0 else decode_body(body,128,c,cb,j)
                                if not np.array_equal(ref,term.cpu().numpy()):
                                    raise ValueError('packed stripe CPU/CUDA disagreement')
                        if not torch.isfinite(acc).all():raise ValueError('nonfinite prefix')
                cm[role]=sha256_file(path);cm[role+'_bytes']=path.stat().st_size;del w
            pages=[];path=a.out/f'L{i:02d}.joint'
            with path.open('xb') as f:
                for k in range(112):
                    root=sha256(cols[0][k]).digest();pins=[root.hex()];leaves=[up_leaves[k]]
                    for j in range(1,4):
                        body=bytes(cols[j][k]);leaf=frame(n,0,k,j,book,root,body,crc)
                        if open_frame(leaf,n,0,k,j,book,root,len(body),crc)!=body:raise ValueError('down chain')
                        root=sha256(leaf).digest();leaves.append(leaf)
                    if any(len(v)!=LEAF for v in leaves):raise ValueError('changed leaf geometry')
                    blob=b''.join(leaves);f.write(blob);pages.append([*pins,sha256(blob).hexdigest(),*[sha256(v).hexdigest() for v in leaves]])
            cm.update(pages=pages,joint=sha256_file(path),joint_bytes=path.stat().st_size);layers[str(i)]=cm
            print('packed',fmt,'layer',i,flush=True)
    save(a.out/'catalog.json',dict(format=fmt,book=book.hex(),maps=MAPS,shards={n:v[1] for n,v in SHARDS.items()},layers=layers))
    save(a.out/'result.json',dict(catalog=sha256_file(a.out/'catalog.json'),book=book.hex(),gpu=GPU,idle=idle,scope=cg.name,
        events=(cg/'memory.events').read_text(),host_peak=int((cg/'memory.peak').read_text())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('model','maps','table','lib','out'):p.add_argument(n,type=Path)
    p.add_argument('--trellis',action='store_true');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
