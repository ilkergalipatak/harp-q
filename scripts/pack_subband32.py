"""Reframe the authenticated V4 upper children. No BF16 source or language inputs."""
import argparse
from hashlib import sha256
from pathlib import Path
from audit_ffn_floor import read
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.channel_bands import LEAF,split_bundle
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.subband32 import BUNDLE,cut_up,cut_down,join,open_subframe,subframe
from harpq.v4_prefix import BOOK,HEAD,open_frame
from qgroup_study import CRC,GPU


def pack(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    if sha256_file(a.crc)!=CRC:raise ValueError('CRC identity')
    crc=native_checksum(a.crc);cat=read(a.bank/'catalog.json',VBANK,2<<20);layers={};book=bytes.fromhex(BOOK)
    for i in range(32):
        name=f'L{i:02d}';cm=cat['layers'][str(i)];path=a.out/(name+'.sub');index=a.out/(name+'.index')
        source=a.bank/(name+'.joint');up=f'model.layers.{i}.mlp.up_proj';down=up.replace('up_proj','down_proj');digest=sha256()
        with source.open('rb') as f,path.open('xb') as dest,index.open('xb') as ix:
            for k,pins in enumerate(cm['pages']):
                blob=f.read(4*LEAF);digest.update(blob)
                if sha256(blob).hexdigest()!=pins[1]:raise ValueError('V4 group identity')
                old=split_bundle(blob,pins[2:]);uproot=HEAD.unpack_from(old[0])[6];dr=bytes.fromhex(pins[0])
                upbody=open_frame(old[0],up,k*128,0,1,book,uproot,34*4096,crc);bodies=[upbody]
                for j in (1,2,3):
                    bodies.append(open_frame(old[j],down,0,k,j,book,dr,34*4096,crc));dr=sha256(old[j]).digest()
                check=[[] for _ in range(4)]
                for lane in range(4):
                    b=4*k+lane;par=bytes.fromhex(pins[0])
                    for j,v in enumerate(bodies):
                        role=down if j else up;part=cut_down(v,lane) if j else cut_up(v,lane);root=par if j else uproot
                        small=subframe(role,b,max(1,j),root,part,crc);h=sha256(small).digest();dest.write(small);ix.write(h)
                        check[j].append(open_subframe(small,role,b,max(1,j),root,crc))
                        if j:par=h
                if any(join(p,'down' if j else 'up')!=bodies[j] for j,p in enumerate(check)):raise ValueError('lossy reframing')
            if f.read(1) or digest.hexdigest()!=cm['joint']:raise ValueError('different V4 matrix')
        if path.stat().st_size!=448*BUNDLE or index.stat().st_size!=448*128:raise ValueError('wrong bank geometry')
        layers[str(i)]=[sha256_file(path),sha256_file(index)]
        print('packed',i,flush=True)
    save(a.out/'catalog.json',dict(format='HQVS3201',bank=VBANK,layers=layers))
    save(a.out/'result.json',dict(catalog=sha256_file(a.out/'catalog.json'),gpu=GPU,idle=idle,scope=cg.name,
         host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('bank','crc','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):pack(a)
