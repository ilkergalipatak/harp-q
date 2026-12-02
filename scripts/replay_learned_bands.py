"""Real map/base/joint file reads for one token; independently check degraded operators."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from audit_ffn_floor import load,read
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.channel_bands import LEAF,band_part,pick
from harpq.band_gains import PAGE,read_gains
from harpq.learned_bands import MAPS,PACKED,decode_map
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.w2_first import decode, size
from harpq.w2_sparse import unpage
from native_w2_first import BANK,SIDE
from qgroup_study import CRC,GPU
from replay_channel_bands import direct
from score_learned_bands import bases,decode_joint,dev,down_endpoints
from score_w2_first import expand


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    paid=a.gains is not None
    if paid and a.funded:raise ValueError('incompatible routes')
    sc=read(a.score/'result.json',a.score_pin);w=load(a.score/'witness.npz',sc['witness'],24<<20 if paid or a.funded else 12<<20)
    cm=read(a.bank/'catalog.json',PACKED,2<<20)['layers'];maps=read(a.maps/'manifest.json',MAPS)['maps']
    sx=read(a.side/'manifest.json',SIDE)['matrices'];crc=native_checksum(a.crc)
    if sha256_file(a.crc)!=CRC:raise ValueError('CRC identity')
    shifts=torch.tensor([0,2,4,6],device='cuda',dtype=torch.uint8);outs={};logs={};host=[];gpu=[];mapbytes=0
    pages={};gain_host=[];gain_gpu=[];suffix='7' if paid else ''
    if paid:
        cat=read(a.gains/'manifest.json',sc['tables'])
        if cat['bank']!=PACKED or cat['maps']!=MAPS:raise ValueError('wrong gain parent')
    for i in range(32):
        name=f'L{i:02d}.coact';raw,z=direct(a.maps/name,0,32768,32768);mapbytes+=z
        if sha256(raw).hexdigest()!=maps[name] or cm[str(i)]['map']!=maps[name]:raise ValueError('wrong map')
        o=decode_map(raw,i).astype('i8');host.append((o,np.argsort(o)));gpu.append(tuple(dev(v) for v in host[-1]))
        if paid:
            name=f'L{i:02d}.gain'
            try:raw,z=direct(a.gains/name,0,PAGE,PAGE)
            except FileNotFoundError:raw,z=b'',0
            status='missing' if not raw else 'ok' if sha256(raw).hexdigest()==cat['pages'][name] else 'invalid'
            gs=read_gains(raw,i,PACKED) if status=='ok' else np.ones((2,14336),'<f2')
            pages[str(i)]=[status,z];gain_host.append(gs[:,o].copy());gain_gpu.append(dev(gain_host[-1]))
    for i in range(32):
        k=f'L{i:02d}_';n=f'model.layers.{i}.mlp.down_proj';u=n.replace('down_proj','up_proj')
        perm,inv=gpu[i];gate=dev(w[k+'gate'+suffix])[perm];x=dev(w[k+'x'+suffix]);m=cm[str(i)];base=side=child=0
        def baseparts(name,c,r,pin):
            z=r//128*size(c,'g0');b,charged=direct(a.bank/(name+'.g0'),0,z,z);p,h=bases(b,name,c,pin,crc)
            weights=torch.cat([expand([dev(np.frombuffer(v,'u1'))],'t',c,shifts) for v in p])
            return p,h,weights,charged
        ub,uh,wu,g=baseparts(u,4096,14336,m['up']);base+=g
        db,_,wd,g=baseparts(n,14336,4096,m['down']);base+=g
        y=wu@x;selected=pick((gate*y).cpu().numpy(),7 if paid else 23 if a.funded else 8).tolist()
        if selected!=w[k+('seven' if paid else 'routes')][0,16].tolist():raise ValueError('live routing mismatch')
        if paid:
            y*=gain_gpu[i][0];down_gain=gain_gpu[i][1].clone()
        calls=[]
        for j in selected:
            try:blob,z=direct(a.bank/f'L{i:02d}.joint',j*4*LEAF,4*LEAF,112*4*LEAF)
            except FileNotFoundError:
                calls.append([j,'missing',0]);continue
            child+=z
            if sha256(blob).hexdigest()!=m['pages'][j][1]:
                calls.append([j,'invalid',z]);continue
            ds=[band_part(p,'g0',14336,j) for p in db]
            ch,tiles=decode_joint(blob,j,n,ub[j],uh[j],ds,m['pages'][j],crc)
            sl=slice(128*j,128*(j+1));y[sl]=dev(decode([ub[j],ch],'t',4096))@x
            wd[:,sl]=down_endpoints(tiles,shifts)[1];calls.append([j,'applied',z])
            if paid:down_gain[sl]=1
        raw,side=direct(a.side/(n+'.top'),0,4096,4096)
        if sha256(raw).hexdigest()!=sx[n]['top']:raise ValueError('exact page identity')
        ix,words=unpage(raw,n,BANK,4096*14336,'top');rr=ix.astype('i8')//14336;cc=host[i][1][ix.astype('i8')%14336]
        value=(words.astype('u4')<<16).view('f4');wd[dev(rr),dev(cc)]=dev(value)
        dx=y*gate;down=wd@(dx*down_gain if paid else dx)
        for name,t in [('up',y[inv]),('dx',dx[inv]),('down',down)]:outs[k+name]=t.cpu().numpy()
        if a.faults and i in (0,17):
            low=np.concatenate([decode([v],'t',4096).astype('f8')@w[k+'x'+suffix].astype('f8') for v in ub])
            z=low*w[k+'gate'+suffix][host[i][0]];ref=[]
            if paid:z*=gain_host[i][0].astype('f8')*gain_host[i][1]
            for h,p in enumerate(db):
                ws=decode([p],'t',14336);sel=rr//128==h;ws[rr[sel]%128,cc[sel]]=value[sel];ref.append(ws.astype('f8')@z)
            ref=np.concatenate(ref);outs[k+'fallback_ref']=ref
            if np.linalg.norm(ref-outs[k+'down'])>2e-5*np.linalg.norm(ref):raise ValueError('wrong fallback result')
        logs[str(i)]=dict(child=child,base=base,side=side,calls=calls)
    f=a.out/'outputs.npz'
    with f.open('xb') as fp:np.savez_compressed(fp,**outs)
    save(a.out/'result.json',dict(score=a.score_pin,bank=PACKED,mapbytes=mapbytes,layers=logs,output=sha256_file(f),gpu=GPU,idle=idle,
         **(dict(gain_pages=pages,tables=sc['tables']) if paid else {}),
         scope=cg.name,host_peak=int((cg/'memory.peak').read_text()),gpu_peak=torch.cuda.max_memory_reserved(),events=(cg/'memory.events').read_text()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('maps','bank','side','score','crc','out'):p.add_argument(n,type=Path)
    p.add_argument('score_pin');p.add_argument('--faults',action='store_true');p.add_argument('--gains',type=Path)
    p.add_argument('--funded',action='store_true');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
