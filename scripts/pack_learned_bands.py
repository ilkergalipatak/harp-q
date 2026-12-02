"""Build paid coactivation bands; prove identity encoder and lossless up-row permutation."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from audit_rank_budget import read
from audit_w2_first import BANK
from budget_scope import cgroup,save
from build_w2_first import batch
from harpq import mixtral_wsl as wsl
from harpq.channel_bands import TAGS,LEAF,band_frame,band_part
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import MAPS,decode_map,shuffle_up
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from harpq.w2_first import encode,wrap,unwrap,size
from harpq.w4_activation import CATALOG
from qgroup_study import CRC,GPU


def up_rows(a,n,v,m,perm,crc):
    c=4096;parts=[[],[]];pins=[m['sha']['g0'],v['sha']['diag']]
    with ExitStack() as st:
        fs=[st.enter_context(p.open('rb')) for p in (a.bank/(n+'.g0'),a.fit/'diag'/(n+'.t1'))];hs=[sha256(),sha256()]
        for row in range(0,14336,128):
            parent=bytes(32)
            for k,t in enumerate(TAGS[:2]):
                f=fs[k].read(size(c,t));parts[k].append(unwrap(f,n,row,c,t,parent,crc));hs[k].update(f);parent=sha256(f).digest()
        if [h.hexdigest() for h in hs]!=pins or any(f.read(1) for f in fs):raise ValueError('wrong original up')
    moved=[shuffle_up(z,t,c,perm) for z,t in zip(parts,TAGS[:2],strict=True)]
    inv=np.argsort(perm)
    if any(shuffle_up(z,t,c,inv)!=p for z,t,p in zip(moved,TAGS[:2],parts,strict=True)):raise ValueError('up row round trip')
    del parts
    leaves=[]
    with (a.out/(n+'.g0')).open('xb') as base:
        for j,(g,t) in enumerate(zip(*moved,strict=True)):
            f=wrap(n,128*j,c,'g0',bytes(32),g,crc);base.write(f)
            leaves.append(wrap(n,128*j,c,'t1',sha256(f).digest(),t,crc))
    return leaves,sha256_file(a.out/(n+'.g0'))


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);torch.use_deterministic_algorithms(True)
    if sha256_file(a.crc)!=CRC:raise ValueError('wrong CRC')
    crc=native_checksum(a.crc);bank=read(a.bank/'manifest.json',BANK)['matrices'];v=read(a.fit/'manifest.json',CATALOG)['matrices']
    maps=read(a.maps/'manifest.json',MAPS)['maps'];layers={}
    with ExitStack() as st:
        for f,(z,h) in SHARDS.items():
            if (a.model/f).stat().st_size!=z or sha256_file(a.model/f)!=h:raise ValueError('wrong BF16 source')
        fs=[st.enter_context(safe_open(a.model/f,framework='pt',device='cpu')) for f in SHARDS]
        refs={k:f for f in fs for k in f.keys()}
        for i in range(32):
            n=f'model.layers.{i}.mlp.down_proj';u=n.replace('down_proj','up_proj');m=bank[n];c=14336;r=4096
            fn=f'L{i:02d}.coact';perm=decode_map(bound_bytes(a.maps/fn,maps[fn],32768),i)
            order=torch.from_numpy(perm.astype('i8')).cuda();raw=refs[n+'.weight'].get_slice(n+'.weight')
            if raw.get_shape()!=[r,c] or raw.get_dtype()!='BF16':raise ValueError('wrong matrix')
            up,upbase=up_rows(a,u,v[u],bank[u],perm,crc);ident={t:sha256() for t in TAGS}
            cb={k:np.array(val,'<f4') for k,val in m['tables'].items()};tables={k:torch.from_numpy(z).cuda() for k,z in cb.items()}
            cols=[[bytearray() for _ in range(112)] for _ in TAGS]
            with (a.out/(n+'.g0')).open('xb') as base:
                for start in range(0,r,512):
                    x=raw[start:start+512].cuda().float()
                    for refit in (False,True):
                        z=x.index_select(1,order) if refit else x;o,_=batch(z,tables)
                        if refit and start==0:
                            cpu=encode(z[:128].cpu().numpy(),'t',cb['t'])
                            if any(y!=o[t][0].tobytes() for y,t in zip(cpu,TAGS,strict=True)):raise ValueError('NumPy encoder mismatch')
                        for j in range(len(x)//128):
                            row=start+128*j;parent=bytes(32)
                            for t,bands in zip(TAGS,cols,strict=True):
                                body=o[t][j].tobytes();f=wrap(n,row,c,t,parent,body,crc);parent=sha256(f).digest()
                                if not refit:ident[t].update(f);continue
                                if t=='g0':base.write(f)
                                for k,col in enumerate(bands):col.extend(band_part(body,t,c,k))
            if any(h.hexdigest()!=m['sha'][t] for t,h in ident.items()):raise ValueError('identity re-encoder differs')
            pages=[]
            with (a.out/f'L{i:02d}.joint').open('xb') as joint:
                for k in range(112):
                    root=sha256(cols[0][k]).digest();pins=[root.hex()];chunks=[up[k]]
                    for j in (1,2,3):
                        f=band_frame(n,k,j,root,bytes(cols[j][k]),crc);root=sha256(f).digest();chunks.append(f)
                    if any(len(f)!=LEAF for f in chunks):raise ValueError('frame cost changed')
                    blob=b''.join(chunks);joint.write(blob);pages.append([*pins,sha256(blob).hexdigest(),*[sha256(z).hexdigest() for z in chunks]])
            layers[str(i)]=dict(map=maps[fn],up=upbase,down=sha256_file(a.out/(n+'.g0')),pages=pages,identity={t:h.hexdigest() for t,h in ident.items()})
            print('refit',i,flush=True)
    save(a.out/'catalog.json',dict(format='HQPM-JOINT1',maps=MAPS,source=BANK,up=CATALOG,layers=layers))
    save(a.out/'result.json',dict(catalog=sha256_file(a.out/'catalog.json'),gpu=GPU,idle=idle,scope=cg.name,
        host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('model','bank','fit','maps','crc','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
