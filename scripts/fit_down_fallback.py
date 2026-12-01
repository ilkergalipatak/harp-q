"""Measure a portable missing-tail estimate without any activations or text."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from safetensors import safe_open
from budget_scope import cgroup
from build_down_leaf_gain import checkpoint
from harpq.anchor_packets import read_matrix
from harpq.down_fallback import fields,geometry,moments,fit_table,error,wire,unwire
from harpq.down_generation import PACK,DOWNS
from harpq.integrity import sha256_file
from harpq.mistral_cell_pack import wire_name
from harpq.mistral_cells import decode
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from qgroup_study import CRC,MANIFEST,write
from score_mlp_leaf_trade import read


def build(a):
    cg=cgroup(4);owners=checkpoint(a.model,True)
    cat=read(a.pack/'manifest.json',PACK)
    if (cat['original']!=MANIFEST or set(cat['matrices'])!=DOWNS or sha256_file(a.crc)!=CRC
        or cat['shards']!={k:list(v) for k,v in SHARDS.items()}):raise ValueError('MC1 identity')
    crc=native_checksum(a.crc);stats={};layers={};tabs=None;pin=None
    for parity in (0,1):
        for i in range(parity,32,2):
            n=f'model.layers.{i}.mlp.down_proj';d=3 if i in (1,24,29,30) else 2
            catrow=cat['matrices'][n];v=geometry(d)[0];m=np.zeros((3,len(v)),'f8')
            old=new=0.;bill=count=0
            with safe_open(owners[n],framework='pt',device='cpu') as shard:
                ref=shard.get_slice(n+'.weight')
                if ref.get_shape()!=[4096,14336] or ref.get_dtype()!='BF16':raise ValueError('tensor')
                for row,parts,cost in read_matrix(a.pack,wire_name(n),catrow,d,crc):
                    if len(parts)!=d:raise ValueError('short parent')
                    bill+=cost;j=(i+row//128)%16;s,neg,k=fields(parts,14336)
                    def sample(x):return x.reshape(128,112,-1)[j::16].reshape(-1,x.shape[1])
                    s,neg,k=(sample(x) for x in (s,neg,k))
                    y=ref[row:row+128].float().numpy()[j::16].reshape(-1,128)
                    u=np.where(neg,-y,y);m+=moments(k,s,u,len(v));count+=y.size
                    # Independent direct residual norm using the ordinary MC1 decoder.
                    z=decode(parts,14336)[j::16].reshape(-1,128)
                    old+=float(np.square(z.astype('f8')-y).sum())
                    if parity:
                        w=np.where(neg,-1.,1.)*s*tabs[d][k]
                        new+=float(np.square(w-y).sum())
            if count!=4096*14336//16 or bill!=sum(catrow['size'][:d]):raise ValueError('incomplete sample')
            np.testing.assert_allclose(error(m,v),old,rtol=1e-9)
            if parity:np.testing.assert_allclose(error(m,tabs[d]),new,rtol=1e-9)
            layers[i]=dict(depth=d,weight_count=count,bytes=bill,sources=catrow['sha'][:d],
                           moments=m.tolist(),old=old,new=new if parity else None)
            if not parity:stats[d]=stats.get(d,0)+m
        if not parity:
            raw=wire({d:fit_table(m,d) for d,m in stats.items()});tabs=unwire(raw);pin=sha256(raw).hexdigest()
            with (a.out/'fallback.f16').open('xb') as f:f.write(raw)
            print('even-only table sealed',pin,flush=True)
    ratios={d:sum(layers[i]['new'] for i in range(1,32,2) if layers[i]['depth']==d)/
               sum(layers[i]['old'] for i in range(1,32,2) if layers[i]['depth']==d) for d in (2,3)}
    passed=ratios[2]<=.95 and ratios[3]<=.99 and all(layers[i]['new']<layers[i]['old'] for i in range(1,32,2))
    ev=dict(z.split() for z in (cg/'memory.events').read_text().splitlines())
    if ev['oom']!='0' or ev['oom_kill']!='0':raise ValueError('OOM')
    write(a.out/'weights.json',dict(advance=passed,table=pin,mc1=PACK,shards=SHARDS,layers=layers,
         ratios=ratios,scope=cg.name,peak=int((cg/'memory.peak').read_text()),events=ev))
    print('held-out parent SSE ratios',ratios,'advance',passed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('model','pack','crc','out'):p.add_argument(n,type=Path)
    build(p.parse_args())
