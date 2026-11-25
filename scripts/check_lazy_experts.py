"""RTX 4090 offline expert-local integrity study. No global model argument on the runtime path."""
import argparse
import json
import os
from pathlib import Path
import re

import numpy as np

from harpq.integrity import sha256_file
from harpq.lazy_experts import LazyExperts
from harpq.mixtral_plan import CONFIG_SHA
from harpq.routed_experts import expected_calls,fixture_matrix
from check_routed_experts import CASES, CountedSession, bind_experts, block_bytes, inputs, make_router, require

SET_SHA='83a7bae29771f59106cf639c9ba68dc9164bf5675443a818208e6273918fb011'
ORACLE_AUDIT='95c8756ad781b02f98ea46d105d16ba823f76db8a5d103316b108fe4bcdbcb78'


def save(p,v):
    with p.open('x') as f:json.dump(v,f,sort_keys=True,allow_nan=False)


def run(a):
    import torch
    from harpq.torch_projection import ProjectionSession
    from mistral_mixed_inputs import device_settings
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';device_settings()
    require(sha256_file(a.metadata/'config.json')==CONFIG_SHA,'wrong architecture')
    a.out.mkdir(mode=0o700)
    events=[];steps={}
    def open_expert(path):
        before=block_bytes()
        session=ProjectionSession(a.library,path,0,0,reuse_stage_source=True)
        events.append(dict(expert=int(path.name[7:]),open_process_bytes=block_bytes()-before))
        return session
    with torch.inference_mode():
        block=make_router(a.metadata)
        with LazyExperts(a.packages,SET_SHA,torch.cuda.current_device(),open_expert) as pool:
            monitor=CountedSession(pool)
            st=bind_experts(block,monitor)
            require(not events and not any(pool.opens),'unexpected eager expert open')
            # Marker is outside the package; its position in strace independently bounds boot.
            (a.out/'router-ready').touch(exist_ok=False)
            for i in ((2,2) if a.suite=='pair' else range(len(CASES))):
                label,p,pairs=CASES[i]; key=label+'-repeat' if label in steps else label
                monitor.calls.clear();monitor.block_deltas.clear();st.names.clear();st.counts.clear()
                x=inputs(i,pairs);st.prefix=p;before=len(events);start=block_bytes()
                y,logits=block(x.unsqueeze(0));torch.cuda.synchronize()
                process=block_bytes()-start
                require(torch.isfinite(y).all().item() and torch.equal(logits,x[:,:8]) and
                        logits.topk(2,dim=-1).indices.tolist()==[list(v) for v in pairs], 'invalid routes or output')
                file=a.out/(key+'.npy');np.save(file,y[0].cpu().numpy(),allow_pickle=False)
                steps[key]=dict(events=events[before:],process_bytes=process,calls=monitor.calls.copy(),
                                per_call_bytes=monitor.block_deltas.copy(),array=sha256_file(file))
    save(a.out/'report.json',dict(steps=steps,opens=pool.opens,catalog=SET_SHA,library=sha256_file(a.library),
                                 gpu=torch.cuda.get_device_name(),suite=a.suite))


def audit(run,prior,library):
    require(sha256_file(prior/'audit/report.json')==ORACLE_AUDIT,'unverified prior oracle')
    old=json.loads((prior/'audit/report.json').read_bytes())['steps']
    baseline=json.loads((prior/'stream/report.json').read_bytes())['steps']
    r=json.loads((run/'report.json').read_bytes())
    require(r['catalog']==SET_SHA and r['library']==sha256_file(library) and
            r['gpu']=='NVIDIA GeForce RTX 4090','wrong run identity')
    order=[CASES[i] for i in (2,2)] if r['suite']=='pair' else CASES
    lru=[];opened=[0]*8;ret={}
    for label,p,pairs in order:
        key=label+'-repeat' if label in ret else label
        s=r['steps'][key];g=old[label];calls=s['calls']
        wanted=[];ids=[]
        for e,w,n in expected_calls(pairs):
            ids.append((fixture_matrix(e,w),n))
            if e not in lru:
                if len(lru)==2:lru.pop(0)
                wanted.append(e);opened[e]+=1
            else:lru.remove(e)
            lru.append(e)
        require(calls==baseline[label]['calls'] and [(c['name'],c['rows']) for c in calls]==ids
                and [v['expert'] for v in s['events']]==wanted,'unexpected traffic, expert order or reopen')
        pack=sum(c['ssd_physical'] for c in calls);opened_bytes=sum(v['open_process_bytes'] for v in s['events'])
        actual=s['process_bytes'];inside=s['per_call_bytes']
        require(len(inside)==len(calls) and all(b>=c['ssd_physical'] for c,b in zip(calls,inside,strict=True))
                and pack+opened_bytes<=sum(inside)<=actual,'overlap or undercount in physical byte ledger')
        if key.endswith('-repeat'):require(not wanted and actual==pack,'repeat read beyond packet bytes')
        path=run/(key+'.npy')
        require(sha256_file(path)==s['array']==g['stream_sha'],'changed stream output')
        gold=prior/'oracle'/(label+'.npy');require(sha256_file(gold)==g['oracle_sha'],'changed dense oracle')
        y=np.load(path,allow_pickle=False);ref=np.load(gold,allow_pickle=False)
        require(y.shape==ref.shape==(len(pairs),4096) and np.allclose(y,ref,atol=.002,rtol=.002),
                'dense parity failure')
        ret[key]=dict(opened=wanted,direct=pack,process=actual,open_process_bytes=opened_bytes,
                      remainder=actual-pack-opened_bytes,weight_h2d=g['h2d'],output=s['array'])
    require(set(ret)==set(r['steps']) and r['opens']==opened,'extra step or open')
    return ret


def trace_gate(trace,packages,run):
    """Require positive per-expert evidence, not just absence of a substring."""
    lines=trace.read_text().splitlines(); root=str(packages.resolve())
    marker=[i for i,s in enumerate(lines) if str((run/'router-ready').resolve()) in s]
    require(len(marker)==1,'missing/ambiguous router-ready marker')
    files={2:set(),6:set()}
    for j,line in enumerate(lines):
        require('/harpq-mistral.1EkKjY/full/weights' not in line,'global source accessed')
        if root+'/expert-' not in line:continue
        for value in re.findall(re.escape(root)+r'/expert-(\d+)(?=[/">])',line):
            e=int(value);require(e in files and j>marker[0],'unselected or premature expert access')
            # -yy annotates the successful returned descriptor with its absolute path.
            m=re.search(r'= \d+<'+re.escape(root)+f'/expert-{e}/([^>]+)>',line)
            if m:files[e].add(m.group(1))
    expected={'manifest.json','index.bin','boot.pack','base.pack',*(f'refine-{i}.pack' for i in (1,2,3))}
    require(all(v==expected for v in files.values()),'missing actual successful opens of expected expert files')
    return {str(k):sorted(v) for k,v in files.items()}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('run','audit','cold'))
    p.add_argument('--suite',choices=('pair','all'),default='all')
    for k in ('packages','metadata','library','out','prior','trace'):p.add_argument('--'+k,type=Path)
    a=p.parse_args()
    if a.mode=='run':run(a)
    elif a.mode=='cold':
        from budget_scope import cold_private
        files=sorted(v for v in a.packages.rglob('*') if v.is_file())
        require(len(files)==57 and sha256_file(a.packages/'expert-set.json')==SET_SHA,'expect full private fixture')
        save(a.out,dict(files=len(files),nonresident_pages=cold_private(a.packages,files)))
    else:
        result=audit(a.out,a.prior,a.library)
        evidence=trace_gate(a.trace,a.packages,a.out) if a.trace else None
        print(json.dumps(dict(steps=result,traced_files=evidence),sort_keys=True,allow_nan=False))
