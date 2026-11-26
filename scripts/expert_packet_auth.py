"""Read witnesses for cold full-sized W6 experts; no latency inference from strace."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import re
import sys
from time import perf_counter_ns

import numpy as np
from budget_scope import cold_private,read_bytes,save
from check_lazy_experts import SET_SHA
from check_routed_experts import bind_experts,fixture_matrix,inputs,make_router,require
from harpq.chunk_container import ChunkedContainerReader
from harpq.integrity import sha256_file
from harpq.guard_clock import expert_open_clock
from harpq.lazy_experts import LazyExperts,bound_bytes
from harpq.mixtral_plan import CONFIG_SHA
from harpq.moe_open_trace import audit_reads

GOLD='01164e0dacc621728314392e901b19fa93fc62f7e424bc8c8c118875531ebef8'
PAIRS=[[5,6],[0,5]]
GROUPS=[f'expert-{i}' for i in range(8)]


def catalog(root):
    doc=json.loads(bound_bytes(root/'expert-set.json',SET_SHA,65536))
    return {g:e['manifest_sha256'] for g,e in zip(GROUPS,doc['experts'],strict=True)}


def prepare(a):
    pins={}
    for g,h in catalog(a.packages).items():
        p=a.packages/g
        with ChunkedContainerReader(p) as rd:table=rd.build_demand_table(h)
        with (p/'demand.sha256').open('xb') as f:f.write(table)
        pins[g]=sha256(table).hexdigest()
    save(a.out,dict(version=1,catalog=SET_SHA,groups=pins))
    print(sha256_file(a.out),flush=True)


def pinned(a):
    d=json.loads(bound_bytes(a.seal,a.pin,65536))
    require(d['version']==1 and d['catalog']==SET_SHA and set(d['groups'])==set(GROUPS),'invalid expert pins')
    return d['groups']


def worker(a):
    import torch
    from harpq.streamed_expert import GuardedMixtralMoE
    from harpq.torch_projection import ProjectionSession
    from mistral_mixed_inputs import device_settings
    require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
        text=True).strip() and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong or busy GPU')
    device_settings();pins=pinned(a);require(sha256_file(a.meta/'config.json')==CONFIG_SHA,'wrong config')
    gold=json.loads(bound_bytes(a.gold,GOLD,64000))['results']['opportunity']
    require(gold['pairs']==PAIRS,'wrong audited vectors')
    clock=a.mode=='clock-worker'
    if clock:
        require(sha256_file(a.lib)==a.lib_pin and
                re.search(r'^TracerPid:\s+0$',Path('/proc/self/status').read_text(),re.M),'wrong clock build or traced')
    pairs=PAIRS+[PAIRS[-1]] if clock else PAIRS
    events=[];steps=[];a.out.mkdir(mode=0o700)
    def native(path):
        before=None if clock else read_bytes();s=ProjectionSession(a.lib,path,256<<20,0,reuse_stage_source=True,
                       trusted_demand_sha256=pins[path.name] if a.arm=='demand' else None)
        events.append([path.name,None if clock else read_bytes()-before]);return s
    with torch.inference_mode():
        xs=[inputs(i+2,[pair]).unsqueeze(0) for i,pair in enumerate(PAIRS)]
        if clock:xs.append(xs[-1])
        raw=make_router(a.meta)
        files=sorted(f for f in a.packages.rglob('*') if f.is_file())
        require(len(files)==65,'wrong sealed corpus');pages=cold_private(a.packages,files)
        (a.out/'capture-start').touch(exist_ok=False)
        with LazyExperts(a.packages,SET_SHA,torch.cuda.current_device(),native) as pool:
            st=bind_experts(raw,pool);st.prefix=3;block=GuardedMixtralMoE(raw,pool)
            for i,(x,pair) in enumerate(zip(xs,pairs,strict=True)):
                st.counts.clear();st.names.clear();j=len(events);before=read_bytes()
                if clock:torch.cuda.synchronize();start=perf_counter_ns()
                y,g=block(x);torch.cuda.synchronize()
                if clock:elapsed=perf_counter_ns()-start
                proc=read_bytes()-before
                require(torch.equal(g,x[0,:,:8]) and g.softmax(-1).topk(2).indices.tolist()==[pair]
                        and torch.isfinite(y).all().item(),'wrong route/output')
                require(st.names==[fixture_matrix(e,w) for e in sorted(pair) for w in ('w1','w3','w2')],
                        'wrong expert projections')
                f=a.out/f'{i}.npy';np.save(f,y[0].cpu().numpy(),allow_pickle=False)
                h=sha256_file(f);require(h==gold['hashes'][min(i,1)],'output differs from audited native vector')
                steps.append(dict(sha=h,opens=events[j:],counts=dict(st.counts),process=proc))
                if clock:steps[-1]['ns']=elapsed
            require(block.decisions==len(pairs),'missing guarded call')
    save(a.out/'report.json',dict(arm=a.arm,lib=sha256_file(a.lib),pin=a.pin,steps=steps,pages=pages))


def negative(a):
    import torch
    from harpq.torch_projection import ProjectionSession
    a.out.mkdir(mode=0o700);g='expert-5';source=a.packages/g;pin=pinned(a)[g];name=fixture_matrix(5,'w1')
    x=torch.linspace(-1,1,4096,device='cuda')
    def calc(root,p,digest):
        with ProjectionSession(a.lib,root,256<<20,0,reuse_stage_source=True,trusted_demand_sha256=digest) as session:
            return session.project(name,x,14336,p)
    def fails(fn,part):
        try:fn()
        except RuntimeError as e:
            require(part in str(e).lower(),f'unexpected failure: {e}');return str(e)
        raise ValueError('corrupt base/trust emitted output')
    result={}
    with torch.inference_mode():
        w2,c=calc(source,1,None);w6,b=calc(source,3,None)
        require((c['effective'],b['effective'],c['stop'],b['stop'])==(1,3,0,0),'invalid eager oracle')
        result['wrong_pin']=fails(lambda:calc(source,1,'0'*64),'sha-256')
        for case,omit in [('no-base','base.pack'),('no-residual','refine-1.pack'),('bad-padding',None)]:
            dest=a.out/case
            shutil.copytree(source,dest,ignore=(shutil.ignore_patterns(omit) if omit else None))
            if case=='no-base':
                require(not (dest/'base.pack').exists(),'base control must omit the base pack')
                result[case]=fails(lambda:calc(dest,1,pin),'cannot open container file');continue
            if case=='bad-padding':
                with ChunkedContainerReader(source,trusted_demand_sha256=pin) as rd:
                    rec=next(r for r in rd.records if r.stage==3 and r.metadata['matrix_id']==name
                             and r.metadata['chunk_index']==0)
                require(rec.length%4096!=0,'no physical padding')
                with (dest/rec.pack_name).open('r+b') as f:
                    pos=rec.offset+rec.length;f.seek(pos);b=f.read(1);require(len(b)==1,'short physical pack')
                    f.seek(pos);f.write(bytes([b[0]^1]))
                y,c=calc(dest,3,pin);require(torch.equal(y,w6) and (c['effective'],c['stop'])==(3,0),
                                             'unused padding corrupted W6')
            y,c=calc(dest,4,pin);ref,eff,stop=(w6,3,2) if omit is None else (w2,1,1)
            require(torch.equal(y,ref) and (c['effective'],c['stop'])==(eff,stop),'wrong residual fallback')
            result[case]=dict(prefix=eff,stop=stop,bit_exact=True)
    save(a.out/'report.json',dict(lib=sha256_file(a.lib),pin=a.pin,result=result))


def audit(a):
    root=a.packages;pins=pinned(a);opens={g:int(g in ('expert-0','expert-5','expert-6')) for g in GROUPS}
    sizes={};tables={};direct=Counter();logical=0
    for g,h in catalog(root).items():
        manifest=json.loads(bound_bytes(root/g/'manifest.json',h,65536))
        sizes[g]={v['name']:v['size'] for v in manifest['packs']}
        tables[g]=44+32*manifest['packet_count']
        if not opens[g]:continue
        with ChunkedContainerReader(root/g,trusted_demand_sha256=pins[g]) as rd:
            for rec in rd.records:
                if rec.stage>=3:continue
                stat=(root/g/rec.pack_name).stat();n=(rec.length+4095)//4096*4096
                direct[stat.st_dev,stat.st_ino,rec.offset,n]+=1;logical+=rec.length
    expected=sum(key[-1]*n for key,n in direct.items());summary={};sequences=[];both=[]
    for arm in ('eager','demand'):
        report=json.loads((a.out/arm/'report.json').read_bytes())
        require(report['arm']==arm and report['pin']==a.pin and report['lib']==sha256_file(a.lib),'wrong arm')
        # Exclude mincore/mmap used only to verify the cold start. Account for all
        # successful synchronous read variants and mappings after the marker.
        trace=(a.out/f'{arm}.strace').read_text().splitlines()
        mark=[i for i,s in enumerate(trace) if str(a.out/arm/'capture-start') in s and 'openat(' in s]
        require(len(mark)==1,'missing/duplicate cold-start boundary');phase=trace[mark[0]+1:]
        for g in GROUPS:
            if not opens[g]:require(not any(str(root/g)+'/' in s for s in phase),'idle expert accessed')
        reads=(s for s in phase if re.search(r'\b(?:pread64|read|readv|preadv|preadv2|mmap)\(',s))
        sync=audit_reads(reads,root=root,sizes=sizes,opens=opens,tables=tables,mode='extent' if arm=='eager' else arm)
        lines=(a.out/f'{arm}.direct').read_text().splitlines()
        require(not any(s.startswith('harpq_readv') for s in lines),'unexpected extent mode')
        seq=[tuple(map(int,s.split()[1:])) for s in lines if s.startswith('harpq_extent ')]
        require(Counter(seq)==direct,'unexpected direct pack/offset/length');sequences.append(seq)
        steps=report['steps'];counts=[s['counts'] for s in steps];both.append(counts)
        require([e for s in steps for e,_ in s['opens']]==['expert-5','expert-6','expert-0']
                and [c['gpu_hits'] for c in counts]==[0,864] and len(steps)==2
                and all(c['requests']==1728 and not c['ram_hits'] and not c.get('fallback_projections') for c in counts)
                and sum(c['ssd_physical'] for c in counts)==expected
                and sum(c['weight_h2d'] for c in counts)==logical,'wrong cache/traffic')
        summary[arm]=dict(sync=sync,direct_bytes=expected,direct_reads=len(seq),h2d_bytes=logical,
            pages=report['pages'],process_bytes=sum(s['process'] for s in steps),
            open_process_bytes=sum(b for s in steps for _,b in s['opens']),
            unused_W8_sync=sum(sizes[g]['refine-3.pack']*opens[g] for g in GROUPS) if arm=='eager' else 0,
            output_shas=[s['sha'] for s in steps],worker=sha256_file(a.out/arm/'report.json'))
    require(sequences[0]==sequences[1] and both[0]==both[1] and
            summary['eager']['pages']==summary['demand']['pages'],'read sequence, cache or cold corpus differs')
    n=json.loads((a.out/'negative/report.json').read_bytes())
    require(n['lib']==sha256_file(a.lib) and n['pin']==a.pin and
            set(n['result'])=={'wrong_pin','no-base','no-residual','bad-padding'},'missing negative controls')
    save(a.out/'audit.json',dict(catalog=SET_SHA,gold=GOLD,seal=a.pin,lib=sha256_file(a.lib),
         negative=n['result'],arms=summary))


TRACE_PROOF='b0675243134f421349476c4b79257952d55a2c4d5f6359ebdbac6b8d1e7d4e4d'
ORDER=(('eager','demand'),('demand','eager'),('demand','eager'),('eager','demand'))


def clocks(a):
    """Fresh processes; fixed balanced order; compare against the separately traced witnesses."""
    proof=json.loads(bound_bytes(a.proof/'audit.json',TRACE_PROOF,65536))
    require(proof['seal']==a.pin and a.lib_pin==sha256_file(a.lib) and proof['lib']!=a.lib_pin,'wrong evidence')
    a.out.mkdir(mode=0o700)
    times={'eager':[],'demand':[]};workers={}
    for rep,order in enumerate(ORDER):
        for arm in order:
            ref=proof['arms'][arm]
            old=json.loads(bound_bytes(a.proof/arm/'report.json',ref['worker'],65536))['steps']
            d=a.out/f'{rep}-{arm}'
            subprocess.run([sys.executable,__file__,'clock-worker',a.packages,d,'--lib',a.lib,'--lib-pin',a.lib_pin,
                '--meta',a.meta,'--gold',a.gold,'--seal',a.seal,'--pin',a.pin,'--arm',arm],check=True)
            r=json.loads((d/'report.json').read_bytes());steps=r['steps']
            require((r['arm'],r['lib'],r['pin'],r['pages'],len(steps))==(arm,a.lib_pin,a.pin,ref['pages'],3),
                    'clock setup differs')
            for i,s in enumerate(steps):
                require(s['sha']==sha256_file(d/f'{i}.npy')==ref['output_shas'][min(i,1)],'clock output differs')
                if i<2:
                    require(s['counts']==old[i]['counts'] and [g for g,_ in s['opens']]==[g for g,_ in old[i]['opens']],
                            'clock route, cache or traffic differs')
                else:
                    c=s['counts']
                    require(not s['opens'] and c['requests']==c['gpu_hits']==1728 and c['ssd_physical']==c['weight_h2d']==0
                            and not c.get('fallback_projections'),'negative control not fully GPU resident')
            times[arm].append([s['ns'] for s in steps]);workers[d.name]=sha256_file(d/'report.json')
            print(d.name,'verified',flush=True)
    save(a.out/'clock.json',dict(proof=TRACE_PROOF,lib=a.lib_pin,seal=a.pin,workers=workers,
         results=expert_open_clock(times['eager'],times['demand'])))


if __name__=='__main__':
    modes=dict(prepare=prepare,worker=worker,negative=negative,audit=audit,clocks=clocks)
    modes['clock-worker']=worker
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=modes)
    for n in ('packages','out'):p.add_argument(n,type=Path)
    for n in ('lib','seal','meta','gold','proof'):p.add_argument('--'+n,type=Path)
    p.add_argument('--lib-pin')
    p.add_argument('--pin');p.add_argument('--arm',choices=('eager','demand'))
    a=p.parse_args();modes[a.mode](a)
