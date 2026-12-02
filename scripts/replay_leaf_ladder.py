"""GPU replay of one measured position; only purchased aligned leaf prefixes are read."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from audit_ffn_floor import load,read
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.channel_bands import LEAF,band_part,open_band
from harpq.integrity import sha256_file
from harpq.leaf_ladder import counts,extent_lengths,leaf_span
from harpq.learned_bands import MAPS,PACKED,decode_map
from harpq.mistral_packing import native_checksum
from harpq.w2_first import length,size,unwrap
from harpq.w2_sparse import unpage
from native_w2_first import BANK,SIDE
from qgroup_study import CRC,GPU
from replay_channel_bands import direct
from score_learned_bands import bases,dev,down_endpoints
from score_w2_first import expand


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    sc=read(a.score/'result.json',a.score_pin);w=load(a.score/'witness.npz',sc['witness'],40<<20)
    cm=read(a.bank/'catalog.json',PACKED,2<<20)['layers'];maps=read(a.maps/'manifest.json',MAPS)['maps']
    sx=read(a.side/'manifest.json',SIDE)['matrices'];crc=native_checksum(a.crc)
    if sha256_file(a.crc)!=CRC or (sc['maps'],sc['refit'])!=(MAPS,PACKED):raise ValueError('invalid replay ancestry')
    shifts=torch.tensor([0,2,4,6],dtype=torch.uint8,device='cuda');rows={}
    for i in range(32):
        name=f'L{i:02d}.coact';raw,mz=direct(a.maps/name,0,32768,32768);m=cm[str(i)]
        if sha256(raw).hexdigest()!=m['map'] or maps[name]!=m['map']:raise ValueError('map')
        p=decode_map(raw,i).astype('i8');perm,inv=dev(p),dev(np.argsort(p));down=f'model.layers.{i}.mlp.down_proj';up=down.replace('down_proj','up_proj')
        def parent(n,c,r,pin):
            total=r//128*size(c,'g0');b,z=direct(a.bank/(n+'.g0'),0,total,total)
            parts,hs=bases(b,n,c,pin,crc)
            matrix=torch.cat([expand([dev(np.frombuffer(t,'u1'))],'t',c,shifts) for t in parts])
            return parts,hs,matrix,z
        ub,uh,wu,uz=parent(up,4096,14336,m['up']);db,_,wd,dz=parent(down,14336,4096,m['down'])
        raw,sz=direct(a.side/(down+'.top'),0,4096,4096)
        if sha256(raw).hexdigest()!=sx[down]['top']:raise ValueError('side identity')
        ix,words=unpage(raw,down,BANK,4096*14336,'top');rr=dev(ix.astype('i8')//14336);cc=inv[dev(ix.astype('i8')%14336)]
        for arm in ('wide30','shallow46'):
            key=f'L{i:02d}_{arm}_';x=dev(w[key+'x']);gate=dev(w[key+'gate'])[perm];y=wu@x;mat=wd.clone()
            energy=(gate*y).reshape(112,128).double().square().sum(-1)
            ranks=energy.argsort(descending=True,stable=True).cpu().numpy()
            lens=extent_lengths(arm,ranks);calls=[]
            if not np.array_equal(lens,w[key+'extents']) or not np.array_equal(ranks[:counts(arm)[0]],w[key+'rank'][0,16]):
                raise ValueError('independent operator route mismatch')
            for k in np.flatnonzero(lens).tolist():
                h=int(lens[k]);span=leaf_span(k,h);blob,z=direct(a.bank/f'L{i:02d}.joint',*span)
                pins=m['pages'][k];frames=[blob[j*LEAF:(j+1)*LEAF] for j in range(h)]
                if [sha256(v).hexdigest() for v in frames]!=pins[2:2+h]:raise ValueError('selected prefix digest')
                ch=unwrap(frames[0],up,k*128,4096,'t1',uh[k],crc)
                bodies=[b''.join(band_part(g,'g0',14336,k) for g in db)];root=sha256(bodies[0]).digest()
                if root.hex()!=pins[0]:raise ValueError('down base column')
                for j in range(1,h):
                    bodies.append(open_band(frames[j],down,k,j,root,32*length(128,f't{j}'),crc))
                    root=bytes.fromhex(pins[2+j])
                sl=slice(k*128,(k+1)*128);y[sl]=expand([dev(np.frombuffer(t,'u1')) for t in (ub[k],ch)],'t',4096,shifts)@x
                mat[:,sl]=down_endpoints(bodies,shifts)[1];calls.append([k,h,z])
            mat[rr,cc]=dev((words.astype('u4')<<16).view('f4'));result=mat@(y*gate)
            errors={}
            for tag,t in [('up',y[inv]),('down',result)]:
                gold=w[key+tag].astype('f8');err=float(np.linalg.norm(t.cpu().numpy()-gold)/np.linalg.norm(gold))
                if not 0<=err<2e-5:raise ValueError(f'partial projection mismatch {i} {arm} {tag} {err}')
                errors[tag]=err
            rows[key]=dict(calls=calls,errors=errors)
        rows[f'L{i:02d}_cold']=[uz,dz,mz,sz]
        print('verified layer',i,flush=True)
    save(a.out/'result.json',dict(score=a.score_pin,bank=PACKED,gpu=GPU,idle=idle,scope=cg.name,
         events=(cg/'memory.events').read_text(),host_peak=int((cg/'memory.peak').read_text()),rows=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('score','bank','maps','side','crc','out'):p.add_argument(k,type=Path)
    p.add_argument('score_pin');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
