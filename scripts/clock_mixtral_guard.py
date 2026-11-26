"""Time only the selected expert block, not a Mixtral generation or a prefill."""
import argparse
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
from budget_scope import cold_private, read_bytes, save
from check_routed_experts import bind_experts, inputs, make_router, nominal, read, require
from expert_guard_pilot import LIB, SET_SHA, oracle, setup
from harpq.checkpoint_block import expect_sessions
from harpq.chunk_codec import ChunkLayout
from harpq.guard_clock import paired_clock
from harpq.integrity import sha256_file
from harpq.lazy_experts import LazyExperts
from harpq.routed_experts import fixture_matrix

PROOF='90659ef4e3810fa2a603e04961c32e5e1bd14d120db4ec3614b198d31e1ef5f1'
ORDER=((0,1),(1,0),(1,0),(0,1))
LABELS=('opportunity','control')


def routes(a):
    require(sha256_file(a.proof)==PROOF,'unexpected research trace')
    return read(a.proof)['witnesses'][a.label]['pairs']


def worker(a):
    import torch
    from harpq.streamed_expert import GuardedMixtralMoE
    from harpq.torch_projection import ProjectionSession
    pairs=routes(a);setup(a);a.out.mkdir(mode=0o700);steps=[]
    files=sorted(f for f in a.packages.rglob('*') if f.is_file())
    require(len(files)==57,'wrong package set')
    with torch.inference_mode():
        xs=[inputs(i+2,[pair]).unsqueeze(0) for i,pair in enumerate(pairs)]
        raw=make_router(a.meta);pages=cold_private(a.packages,files)
        with LazyExperts(a.packages,SET_SHA,torch.cuda.current_device(),lambda path:
                    ProjectionSession(a.lib,path,256<<20,0,reuse_stage_source=True)) as pool:
            st=bind_experts(raw,pool);st.prefix=3
            block=GuardedMixtralMoE(raw,pool) if a.guard else raw
            for i,(x,pair) in enumerate(zip(xs,pairs,strict=True)):
                st.counts.clear();st.names.clear();before=pool.opens.copy()
                torch.cuda.synchronize();start_reads=read_bytes()
                start=perf_counter_ns()
                y,g=block(x);torch.cuda.synchronize()
                ns=perf_counter_ns()-start
                proc=read_bytes()-start_reads
                require(torch.equal(g,x[0,:,:8]) and g.softmax(-1).topk(2).indices.tolist()==[pair]
                        and torch.isfinite(y).all().item(),'wrong selection/output')
                require(st.names==[fixture_matrix(e,w) for e in sorted(pair) for w in ('w1','w3','w2')],
                        'wrong projection sequence')
                f=a.out/f'{i}.npy';np.save(f,y[0].cpu().numpy(),allow_pickle=False)
                steps.append(dict(ns=ns,counts=dict(st.counts),opens=[v-u for v,u in zip(pool.opens,before)],
                                  process=proc,sha=sha256_file(f)))
            require(not a.guard or block.decisions==2,'not both tokens guarded')
    save(a.out/'report.json',dict(proof=PROOF,pairs=pairs,lib=LIB,package=SET_SHA,guard=a.guard,
         label=a.label,rep=a.rep,pages=pages,device=torch.cuda.get_device_name(),steps=steps))


def audit(a):
    outcomes={};receipts={};worst=0.;pages=sum((p.stat().st_size+4095)//4096 for p in a.packages.rglob('*') if p.is_file())
    for label in LABELS:
        a.label=label;pairs=routes(a);base=a.out/label;refs=read(base/'oracle/report.json')
        require((refs['lib'],refs['package'],refs['routes'])==(LIB,SET_SHA,pairs),'foreign dense result')
        dense=[]
        for i,h in enumerate(refs['sha']):
            path=base/'oracle'/f'{i}.npy';require(sha256_file(path)==h,'dense file changed')
            dense.append(np.load(path,allow_pickle=False))
        require(len(dense)==2,'wrong oracle count')
        clocks=[[],[]];transfers={};hashes=None
        for rep,order in enumerate(ORDER):
            for g in order:
                d=base/f'r{rep}g{g}';r=read(d/'report.json')
                require((r['proof'],r['lib'],r['package'],r['guard'],r['label'],r['rep'],r['pairs'],r['pages'],
                         r['device'])==(PROOF,LIB,SET_SHA,g,label,rep,pairs,pages,'NVIDIA GeForce RTX 4090')
                        and len(r['steps'])==2,'foreign clock receipt')
                receipts[f'{label}/{d.name}']=sha256_file(d/'report.json')
                lru=[];observed=[]
                for i,(s,pair) in enumerate(zip(r['steps'],pairs,strict=True)):
                    lru,opened=expect_sessions(lru,[pair],bool(g));counts=s['counts']
                    require(s['opens']==[int(e in opened) for e in range(8)],'wrong expert opens')
                    wanted=dict.fromkeys(('requests','gpu_hits','ssd_physical','weight_h2d'),0)
                    for e in pair:
                        ms=read(a.packages/f'expert-{e}'/'manifest.json')['matrices']
                        for m in ms:
                            size=nominal(ChunkLayout(m['original_shape'],m['group_size'],4,m['chunk_tile_columns']),3)
                            wanted['requests']+=size['requests']
                            if e in opened:
                                for k in ('ssd_physical','weight_h2d'):wanted[k]+=size[k]
                            else:wanted['gpu_hits']+=size['requests']
                    require(all(counts[k]==v for k,v in wanted.items()) and counts['ram_hits']==0 and
                            not counts.get('fallback_projections') and s['process']>=counts['ssd_physical'],
                            'inconsistent cache/IO accounting')
                    f=d/f'{i}.npy';y=np.load(f,allow_pickle=False);ref=dense[i]
                    require(sha256_file(f)==s['sha'] and y.shape==ref.shape==(1,4096) and
                            np.allclose(y,ref,atol=.002,rtol=.002) and np.isfinite(y).all(),'dense mismatch')
                    observed.append(s['sha']);worst=max(worst,float(np.max(np.abs(y-ref))))
                    if i==1:clocks[g].append(s['ns']);transfers[str(g)]=dict(**wanted,opens=len(opened))
                require(hashes is None or hashes==observed,'native outputs changed');hashes=observed
        outcomes[label]=dict(pairs=pairs,clock=paired_clock(*clocks),transfers=transfers,hashes=hashes)
    save(a.out/'clock-audit.json',dict(proof=PROOF,workers=receipts,lib=LIB,package=SET_SHA,outputs=32,
         dense_max_abs=worst,pages=pages,results=outcomes))
    print(outcomes,worst,flush=True)


def run(a):
    a.out.mkdir(mode=0o700)
    def call(mode,d,*options):
        subprocess.run([sys.executable,__file__,mode,a.proof,a.packages,a.meta,a.lib,d,*options],check=True)
    for label in LABELS:(a.out/label).mkdir(mode=0o700)
    for rep,order in enumerate(ORDER):
        for label in LABELS[::1 if rep%2==0 else -1]:
            for g in order:
                d=a.out/label/f'r{rep}g{g}'
                call('worker',d,'--label',label,'--rep',str(rep),'--guard',str(g))
                print(d.name,label,'complete',flush=True)
    for label in LABELS:call('oracle',a.out/label/'oracle','--label',label)
    call('audit',a.out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['run','worker','oracle','audit'])
    for n in ('proof','packages','meta','lib','out'):p.add_argument(n,type=Path)
    p.add_argument('--label',choices=LABELS);p.add_argument('--rep',type=int,choices=range(4))
    p.add_argument('--guard',type=int,choices=[0,1])
    a=p.parse_args()
    if a.mode=='run':run(a)
    elif a.mode=='worker':worker(a)
    elif a.mode=='oracle':oracle(a,routes=routes(a))
    else:audit(a)
