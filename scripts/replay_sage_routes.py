"""Real external router decisions; CPU cache simulation verified by an independent CUDA rank oracle."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import subprocess

import numpy as np
from budget_scope import save
from embedding_row_pilot import require
from harpq.integrity import sha256_file
from harpq.router_bundle import count_stream, packet_price

SOURCE='f54113bb036721b057756b44dcca07fd02326df8e2812d91e1a97ca65d626806'
REV='323f524347d1239825a03e267a2bcb1e026aa5d9'
CAP=(8,16,32,64)


def inputs(path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    require(sha256_file(path)==SOURCE,'wrong trace')
    tab=pq.read_table(path,columns=['prompt_id','task','token_pos','layer','experts']).combine_chunks()
    require(tab.num_rows==204800 and tab.schema.field('experts').type==pa.list_(pa.int16(),8)
            and not any(col.null_count for col in tab.columns),'invalid source columns')
    pid,pos,layer=[tab[n].to_numpy() for n in ('prompt_id','token_pos','layer')]
    ids=tab['experts'].chunk(0).values;require(not ids.null_count,'null expert')
    order=np.lexsort((layer,pos,pid));shape=(20,256,40)
    def shaped(z):return z[order].reshape(shape)
    p,t,l=map(shaped,(pid,pos,layer));tasks=shaped(tab['task'].to_numpy())
    require((p==p[:,:1,:1]).all() and len(set(p[:,0,0]))==20 and (l==np.arange(40)).all()
            and (t==t[:,:1,:1]+np.arange(256)[None,:,None]).all() and (tasks==tasks[:,:1,:1]).all()
            and list(sorted(Counter(tasks[:,0,0]).values()))==[2]*10,'missing or repeated trace coordinate')
    z=ids.to_numpy().reshape(-1,8)[order].reshape(*shape,8)
    require(z.min()>=0 and z.max()<256 and (np.diff(np.sort(z,axis=-1),axis=-1)!=0).all(),'bad expert IDs')
    return z,[dict(prompt=int(p[i,0,0]),first=int(t[i,0,0]),task=str(tasks[i,0,0])) for i in range(20)]


def rank_oracle(z):
    import torch
    a=torch.from_numpy(z.astype('i8')).cuda().permute(0,2,1,3).reshape(800,256,8)
    device=a.device;last=torch.full((800,256),-1,device=device)
    caps=torch.tensor(CAP,device=device)
    serial=torch.zeros((800,4),dtype=torch.long,device=device);protected=torch.zeros_like(serial)
    # An earlier choice that was older than e (or was absent) adds one to e's serial rank.
    earlier=torch.ones((8,8),dtype=torch.bool,device=device).tril(-1)
    for t in range(256):
        cur=a[:,t];stamp=last.gather(1,cur);known=stamp>=0
        rank=(last[:,None,:]>stamp[:,:,None]).sum(2)
        extra=((stamp[:,None,:]<stamp[:,:,None])&earlier).sum(2)
        def misses(r):return ((~known[:,:,None])|(r[:,:,None]>=caps)).sum(1)
        protected+=misses(rank);serial+=misses(rank+extra)
        last.scatter_(1,cur,(8*t+torch.arange(8,device=device)).expand_as(cur))
    intersect=(a[:,1:,:,None]==a[:,:-1,None,:]).any(-1).sum(-1)
    g=a.reshape(800,64,32).sort(dim=-1).values
    union=1+(g[:,:,1:]!=g[:,:,:-1]).sum(-1)
    def hist(x,n):return (x[:,:,None]==torch.arange(n,device=device)).sum(1)
    return [v.reshape(20,40,-1).cpu().numpy() for v in (serial,protected,hist(intersect,9),hist(union,33))]


def run(a):
    import torch
    z,items=inputs(a.trace)
    require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
            text=True).strip() and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong or busy GPU')
    with torch.inference_mode():proof=rank_oracle(z)
    keys=('serial_misses','protected_misses','overlap','union4')
    for i,item in enumerate(items):
        for j in range(40):
            r=count_stream(z[i,:,j],256,CAP)
            for k,gpu in zip(keys,proof,strict=True):
                require(gpu[i,j].tolist()==r[k],f'CPU/GPU disagreement: {i}/{j}/{k}')
        item.update({k:v[i].sum(0).tolist() for k,v in zip(keys,proof,strict=True)})
    serial,protected,overlap,union=(g.sum((0,1)) for g in proof)
    require(overlap.sum()==20*255*40 and union.sum()==20*64*40 and (protected<=serial).all(),'bad totals')
    price=packet_price(2048,512);trials=[]
    for gpu,host in ((8,32),(16,64)):
        idx=[CAP.index(gpu),CAP.index(host)]
        s,p=[v[idx].tolist() for v in (serial,protected)]
        gains=[1-y/x for x,y in zip(s,p,strict=True)]
        trials.append(dict(gpu=gpu,ram=host,serial=s,protected=p,saved_fraction=gains,
            serial_bytes=[s[0]*price['logical'],s[1]*price['aligned']],
            protected_bytes=[p[0]*price['logical'],p[1]*price['aligned']]))
    out=dict(kind='third-party-decode-trace-replay',source=SOURCE,revision=REV,items=items,price=price,
             ordered_ids_sha256=sha256(z.astype('<i2').tobytes()).hexdigest(),cpu_gpu_equal=True,
             token_count=5120,route_rows=204800,expert_demands=204800*8,torch=str(torch.__version__),
             cuda=torch.version.cuda,device=torch.cuda.get_device_name(),overlap=overlap.tolist(),
             union4=union.tolist(),mean_overlap=float(overlap@np.arange(9)/overlap.sum()),
             mean_union4=float(union@np.arange(33)/union.sum()),trials=trials,
             advance=all(t['saved_fraction'][0]>=.01 and t['saved_fraction'][1]>=0 for t in trials))
    save(a.out,out);print(out['mean_overlap'],out['mean_union4'],trials,'advance',out['advance'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('trace','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
