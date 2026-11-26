"""Full-size native expert-session trial on eight Mistral FFNs with a controlled Mixtral gate."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
from budget_scope import cold_private, read_bytes, save
from check_lazy_experts import SET_SHA
from check_routed_experts import CountedSession, bind_experts, inputs, make_router, nominal, read, require
from harpq.checkpoint_block import expect_sessions, resident_call
from harpq.chunk_codec import ChunkLayout, reassemble_chunks
from harpq.chunk_container import ChunkedContainerReader
from harpq.integrity import sha256_file
from harpq.lazy_experts import LazyExperts, bound_bytes
from harpq.mixtral_plan import CONFIG_SHA
from harpq.quantization import dequantize_prefix
from harpq.routed_experts import expected_calls, fixture_matrix

LIB='6916998e99a1ef696eb844274b6931926008b44b8b38e20a2c7d9be536362016'
ROUTES=((6,2),(2,0),(0,2),(7,4),(4,2))
BUDGET={'zero':(0,0),'gpu':(256<<20,0),'ram':(0,256<<20)}
TIERS=('zero','gpu','ram')


def setup(a):
    import torch
    from mistral_mixed_inputs import device_settings
    require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
            text=True).strip() and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong or busy GPU')
    require(sha256_file(a.lib)==LIB and sha256_file(a.meta/'config.json')==CONFIG_SHA
            and sha256_file(a.packages/'expert-set.json')==SET_SHA,'wrong input')
    device_settings()


def worker(a, *, routes=ROUTES):
    import torch
    from harpq.streamed_expert import GuardedMixtralMoE
    from harpq.torch_projection import ProjectionSession
    setup(a);out=a.out;out.mkdir(mode=0o700);events=[];steps=[]
    gpu,ram=BUDGET[a.tier]
    def native(path):
        before=read_bytes();session=ProjectionSession(a.lib,path,gpu,ram,reuse_stage_source=True)
        events.append([int(path.name.split('-')[1]),read_bytes()-before]);return session
    with torch.inference_mode():
        raw=make_router(a.meta);xs=[inputs(i+2,[pair]) for i,pair in enumerate(routes)]
        files=sorted(p for p in a.packages.rglob('*') if p.is_file())
        require(len(files)==57,'wrong cold corpus');pages=cold_private(a.packages,files)
        with LazyExperts(a.packages,SET_SHA,torch.cuda.current_device(),native) as pool:
            monitor=CountedSession(pool);st=bind_experts(raw,monitor);st.prefix=3
            block=GuardedMixtralMoE(raw,pool) if a.guard else raw
            require(not events,'eager open')
            for i,(x,pair) in enumerate(zip(xs,routes,strict=True)):
                monitor.calls.clear();monitor.block_deltas.clear();before=read_bytes();j=len(events)
                y,g=block(x.unsqueeze(0));torch.cuda.synchronize();proc=read_bytes()-before
                require(torch.equal(g,x[:,:8]) and g.softmax(-1).topk(2).indices.tolist()==[list(pair)]
                        and torch.isfinite(y).all().item(),'wrong selection or output')
                f=out/f'{i}.npy';np.save(f,y[0].cpu().numpy(),allow_pickle=False)
                steps.append(dict(sha=sha256_file(f),opens=events[j:],process=proc,calls=monitor.calls.copy()))
            require(not a.guard or block.decisions==len(routes),'missing protected decode')
    save(out/'report.json',dict(lib=LIB,package=SET_SHA,routes=routes,tier=a.tier,guard=a.guard,
         device=torch.cuda.get_device_name(),pages=pages,route_id_d2h=16*len(routes) if a.guard else 0,steps=steps))
    print(a.tier,a.guard,[len(x['opens']) for x in steps],flush=True)


def oracle(a, *, routes=ROUTES):
    import torch
    import torch.nn.functional as F
    from harpq.mistral_packing import native_checksum
    setup(a);a.out.mkdir(mode=0o700);report=[]
    with torch.inference_mode():
        xs=torch.cat([inputs(i+2,[pair]) for i,pair in enumerate(routes)])
        outputs=torch.zeros_like(xs);co=torch.tensor([4.,2.],device='cuda').softmax(0)
        for e in sorted(set(x for pair in routes for x in pair)):
            selected=[(i,pair.index(e)) for i,pair in enumerate(routes) if e in pair]
            ids,ranks=map(list,zip(*selected));x=xs[ids]
            with ChunkedContainerReader(a.packages/f'expert-{e}',checksum=native_checksum(a.lib)) as rd:
                def proj(v,part):
                    n=fixture_matrix(e,part);l=rd.layout(n)
                    q=reassemble_chunks(l,{(s,c):rd.read_chunk(n,s,c) for s in range(3)
                        for c in range(l.chunk_count)},prefix=3)
                    return F.linear(v,torch.from_numpy(dequantize_prefix(q,3)).cuda())
                outputs[ids]+=proj(F.silu(proj(x,'w1'))*proj(x,'w3'),'w2')*co[ranks,None]
        for i,v in enumerate(outputs):
            f=a.out/f'{i}.npy';np.save(f,v.cpu().numpy()[None],allow_pickle=False);report.append(sha256_file(f))
    save(a.out/'report.json',dict(sha=report,lib=LIB,package=SET_SHA,routes=routes))


def audit(a, *, routes=ROUTES, tiers=TIERS):
    import json
    catalog=json.loads(bound_bytes(a.packages/'expert-set.json',SET_SHA,65536));layouts={}
    for e,entry in enumerate(catalog['experts']):
        p=a.packages/f'expert-{e}'/'manifest.json'
        for m in json.loads(bound_bytes(p,entry['manifest_sha256'],65536))['matrices']:
            layouts[m['id']]=ChunkLayout(m['original_shape'],m['group_size'],4,m['chunk_tile_columns'])
    gold=read(a.out/'oracle/report.json')
    require(gold['lib']==LIB and gold['package']==SET_SHA and gold['routes']==list(map(list,routes))
            and len(gold['sha'])==len(routes),
            'foreign dense oracle')
    receipts={};sums={};hashes=None;worst=0.;lab=('sessions','setup_reads','process','ssd_physical','weight_h2d','gpu_hits','ram_hits')
    pages=sum((p.stat().st_size+4095)//4096 for p in a.packages.rglob('*') if p.is_file())
    control_bytes=16*len(routes)
    for tier in tiers:
        for guard in (False,True):
            key=tier+str(int(guard));d=a.out/key;r=read(d/'report.json')
            receipts[key]=sha256_file(d/'report.json')
            require((r['guard'],r['tier'],r['lib'],r['package'],r['routes'],r['route_id_d2h'])==
                    (guard,tier,LIB,SET_SHA,list(map(list,routes)),control_bytes if guard else 0)
                    and (r['pages'],r['device'])==(pages,'NVIDIA GeForce RTX 4090')
                    and len(r['steps'])==len(routes),'wrong trial or routing controls')
            lru=[];v=dict.fromkeys(lab,0);h=[]
            for i,(s,pair) in enumerate(zip(r['steps'],routes,strict=True)):
                lru,opens=expect_sessions(lru,[list(pair)],guard)
                require([e for e,_ in s['opens']]==opens,'wrong opened experts')
                counted=s['calls'];expected=expected_calls([list(pair)])
                require(len(counted)==len(expected),'wrong projection count')
                for c,(e,w,rows) in zip(counted,expected,strict=True):
                    name=fixture_matrix(e,w);full=nominal(layouts[name],3)
                    require(c['name']==name and c['rows']==rows and c['effective']==3 and not any(c[k]
                            for k in ('stop','discarded','activation_h2d','activation_d2h')),'wrong compute path')
                    want=full if e in opens or tier=='zero' else resident_call(full,tier)
                    require(all(c[k]==v0 for k,v0 in want.items()),f'wrong packet source {key}/{i}/{name}: {c}')
                    for k in lab[3:]:v[k]+=c[k]
                v['sessions']+=len(opens);v['setup_reads']+=sum(b for _,b in s['opens']);v['process']+=s['process']
                require(s['process']>=sum(c['ssd_physical'] for c in counted)+sum(b for _,b in s['opens']),
                        'missing process block charges')
                p=d/f'{i}.npy';g=a.out/'oracle'/f'{i}.npy'
                require(sha256_file(p)==s['sha'] and sha256_file(g)==gold['sha'][i],'file changed')
                y,ref=(np.load(k,allow_pickle=False) for k in (p,g))
                require(y.shape==ref.shape==(1,4096) and np.isfinite(y).all() and
                        np.allclose(y,ref,atol=.002,rtol=.002),'dense oracle disagrees')
                h.append(s['sha']);worst=max(worst,float(np.max(np.abs(y-ref))))
            require(hashes is None or h==hashes,'different native outputs');hashes=h
            sums[key]=v
    save(a.out/'audit.json',dict(lib=LIB,package=SET_SHA,routes=routes,totals=sums,native_vectors=len(sums)*len(routes),
         dense_max_abs=worst,hashes=hashes,guard_route_id_bytes=control_bytes,cold_pages=pages,
         workers=receipts,oracle=sha256_file(a.out/'oracle/report.json')))
    print(sums,worst,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('worker','oracle','audit'))
    for n in ('packages','meta','lib','out'):p.add_argument(n,type=Path)
    p.add_argument('--tier',choices=TIERS,default='zero');p.add_argument('--guard',action='store_true')
    a=p.parse_args();{'worker':worker,'oracle':oracle,'audit':audit}[a.mode](a)
