"""Fit on one quarter of paid up stripes; evaluate a separate quarter against BF16."""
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
from harpq.conditional_up import VBANK,SIZE,accumulate,finish,encode_book,open_book,up_vectors
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import MAPS,decode_map
from harpq.mistral_packing import native_checksum
from harpq.v4_prefix import BOOK,HEAD,decode_body,open_table,open_frame
from preflight_v4 import original
from qgroup_study import CRC,GPU
from score_learned_bands import dev
from v4_device import decode_device


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);torch.use_deterministic_algorithms(True)
    if sha256_file(a.crc)!=CRC:raise ValueError('CRC identity')
    crc=native_checksum(a.crc);book=bytes.fromhex(BOOK);prior=open_table(bound_bytes(a.vbank/'table.page',BOOK,4096))
    cb=dev(prior.astype('f4'));maps=read(a.maps/'manifest.json',MAPS)['maps']
    cat=read(a.vbank/'catalog.json',VBANK,2<<20)['layers'];mass=np.zeros(65536);moment=np.zeros((65536,4))
    size=((HEAD.size+36*4096+4095)//4096)*4096;nfit=0;records={}
    with ExitStack() as st:
        by=original(st,a.model)
        for part in (0,1):
            if part:
                t=finish(mass,moment,nfit,prior);raw=encode_book(t);pin=sha256(raw).hexdigest()
                with (a.out/'up.table').open('xb') as f:f.write(raw)
                cond=dev(open_book(bound_bytes(a.out/'up.table',pin,SIZE),pin).astype('f4'))
            for l in range(32):
                n=f'model.layers.{l}.mlp.up_proj';key=n+'.weight';m=f'L{l:02d}.coact';cm=cat[str(l)]
                perm=decode_map(bound_bytes(a.maps/m,maps[m],32768),l).astype('i8')
                w=by[key].get_tensor(key).cuda().float().index_select(0,dev(perm))
                base=a.vbank/(n+'.g0');errs=np.zeros(2);cnt=0
                if sha256_file(base)!=cm['up']:raise ValueError('parent bank identity')
                with base.open('rb') as f,(a.vbank/f'L{l:02d}.joint').open('rb') as g:
                    for k in range(part,112,4):
                        f.seek(k*size);parent=f.read(size);b=open_frame(parent,n,128*k,0,0,book,book,36*4096,crc)
                        g.seek(4*k*LEAF);child=g.read(LEAF)
                        if sha256(child).hexdigest()!=cm['pages'][k][2]:raise ValueError('wrong paid child')
                        c=open_frame(child,n,128*k,0,1,book,sha256(parent).digest(),34*4096,crc)
                        i,j,s=up_vectors(b,c,128,4096);lo=decode_device(b,128,4096,cb,0)
                        target=w[128*k:128*(k+1)];cnt+=len(i)
                        if not part:accumulate(mass,moment,i,j,s,(target-lo).reshape(-1,4).cpu().numpy())
                        else:
                            old=decode_device(c,128,4096,cb,1)
                            step=(cond[dev(i).long(),dev(j).long()]*dev(s)[:,None]).reshape_as(lo)
                            if k==1 and (not np.array_equal(old.cpu().numpy(),decode_body(c,128,4096,prior,1)) or
                                not np.array_equal(step.cpu().numpy().reshape(-1,4),t[i,j].astype('f4')*s[:,None])):
                                raise ValueError('CUDA/NumPy decoder mismatch')
                            for z,v in enumerate((old,step)):errs[z]+=float((target-(lo+v)).double().square().sum())
                if part:records[str(l)]=dict(vectors=cnt,sse=errs.tolist())
                else:nfit+=cnt
                del w
                if l%8==7:print('part',part,'layer',l,flush=True)
    save(a.out/'result.json',dict(vbank=VBANK,book=BOOK,conditional=pin,bytes=SIZE,train_vectors=nfit,
         cells=int((mass>0).sum()),rows=records,gpu=GPU,idle=idle,scope=cg.name,events=(cg/'memory.events').read_text(),
         host_peak=int((cg/'memory.peak').read_text())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','vbank','maps','crc','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
