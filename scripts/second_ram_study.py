"""One canonical binary, two cache placements; no new weights or changed precision."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from statistics import median

from budget_scope import save
from embedding_row_pilot import require
from harpq.integrity import sha256_file
from mlp_stream_pilot import CAP, HEAD, PANEL, bound, check_calls, inputs, read, worker
from mistral_spare_ram import LIVE

PRED='b2f0de2b05e0a09dd1b75df6fd4756be7108f15c6337fbbc277f37949f53182c'
ORDER=('base','second','second','base')
CREDIT=345419776
TEXT_GOLD='677b7cda05f7fabca14d23b62c3a4048e1abdbe9576066cc733fc9e98e7e1d94'


def token_times(clock):
    require(len(clock)==5 and all(type(t) is int and t>0 for t in clock)
            and all(y>x for x,y in zip(clock,clock[1:])),'missing or unordered CLI events')
    return dict(first_ns=clock[0],last_ns=clock[3],gap_ns=median(y-x for x,y in zip(clock[:3],clock[1:4])))


def compare(a,b,host,step):
    warm=host==4 and step!=0;credit=CREDIT if warm else 0
    x,y=a['counts'],b['counts'];q,t=a['ledger'],b['ledger']
    require(x['ssd_physical']-y['ssd_physical']==q['combined_charged']-t['combined_charged']==credit and
            y['ram_hits']-x['ram_hits']==(1360 if warm else 0) and
            all(x[k]==y[k] for k in ('requests','gpu_hits','weight_h2d')) and len(q['quotes'])==len(t['quotes'])==4
            and [m-n for m,n in zip(q['quotes'],t['quotes'])]==[0,credit,credit,credit],
            'warm cache trial changed precision, packet/H2D work or stage-specific read credit')
    return dict(saved=credit,extra_hits=y['ram_hits']-x['ram_hits'],h2d=y['weight_h2d'],requests=y['requests'],
                aligned=[q['combined_charged'],t['combined_charged']],time_ns=[a['elapsed_ns'],b['elapsed_ns']])


def identity(root):
    log=root/'native-tests.log';cm=root/'native/CMakeCache.txt';src=root/'src'
    text=log.read_text()
    require('100% tests passed, 0 tests failed out of 33' in text and '(Skipped)' not in text and 'Not Run' not in text,
            'incomplete native tests')
    settings={line.split(':',1)[0]:line.split('=',1)[1] for line in cm.read_text().splitlines()
              if not line.startswith(('#','//')) and ':' in line and '=' in line}
    expected=dict(HARPQ_ENABLE_CUDA='ON',HARPQ_ENABLE_IO_URING='ON',HARPQ_CANONICAL_PACKET='ON',
                  HARPQ_PARALLEL_EXTENT_AUTH='ON',HARPQ_FAST_EAGER_SHA='ON',HARPQ_SCALE_TABLE='ON',
                  CMAKE_CUDA_ARCHITECTURES='89',CMAKE_BUILD_TYPE='Release',CMAKE_CUDA_HOST_COMPILER='/usr/bin/g++-12')
    require(all(settings.get(k)==v for k,v in expected.items()),'wrong native cache build flags')
    rev=subprocess.check_output(['git','-C',src,'rev-parse','HEAD'],text=True).strip()
    require(rev.startswith('5195370') and not subprocess.check_output(['git','-C',src,'diff','--name-only','HEAD']),
            'wrong native sources')
    lib=root/'native/native/cuda/libharpq_torch_projection.so'
    return lib,dict(binary=sha256_file(lib),revision=rev,configuration=sha256_file(cm),tests=sha256_file(log))


def scoped_process(d,command,*,control=('nvidia-cuda-mps-control',)):
    # The supervisor must never acquire a CUDA context. A client waiting on
    # 'quit' while its own context is alive deadlocks MPS server shutdown.
    for k in ('pipe','logs'):(d/k).mkdir(mode=0o700)
    env=dict(os.environ,CUDA_MPS_PIPE_DIRECTORY=str(d/'pipe'),CUDA_MPS_LOG_DIRECTORY=str(d/'logs'),
                      CUDA_MPS_PINNED_DEVICE_MEM_LIMIT='0=2560M')
    subprocess.run([*control,'-d'],check=True,env=env,timeout=20)
    try:subprocess.run(command,check=True,env=env)
    finally:subprocess.run(control,input='quit\n',text=True,check=True,env=env,timeout=30)


def scope(a):
    scoped_process(a.out,[sys.executable,__file__,'text-compute' if a.mode=='text-scope' else 'compute',a.root,a.out,a.prior,a.hold,
                          a.matched,a.index,a.seal,'--host',str(a.host),'--layout',a.layout])


def compute(a):
    lib,build=identity(a.root);a.lane='down'
    if a.mode=='text-compute':
        from mlp_text_check import generate
        return generate(a,trial_library=(lib,build['binary']),second_ram=a.layout=='second')
    worker(a,native_build=(lib,build['binary']),second_ram=a.layout=='second')


def audit(a):
    lib,build=identity(a.root);old=read(bound(a.prior/'study/audit.json',LIVE))
    pred=read(bound(a.prior/'index-spare.json',PRED));ids=inputs(a.hold)
    groups=set();hosts={}
    for h in (2,4):
        forecast=pred['hosts'][str(h)]
        require(forecast['aligned_read_credit']==(CREDIT if h==4 else 0),'changed index preflight')
        prevcase=old['hosts'][str(h)]['cases'][1]
        prev=a.prior/'study'/f'h{h}-1-down';ref=read(bound(prev/'run.json',prevcase['report']))
        bound(prev/'scores.npy',prevcase['scores']);runs=[];cases=[]
        for i,layout in enumerate(ORDER):
            d=a.out/f'h{h}-{i}-{layout}';r=read(d/'run.json');on=layout=='second'
            require(r['scores']==ref['scores']==prevcase['scores'] and sha256_file(d/'scores.npy')==r['scores']
                and r['library']==build['binary'] and r['lane']=='down' and r['second_ram'] is on
                and r['host']==h and r['probe']==[0,2,0] and not r['oom'] and 0<r['peak']<=h<<30
                and r['group'] not in groups and len(r['steps'])==3 and r['pages']==ref['pages']>0
                and r['panel']==PANEL and r['cap']==CAP and all(r[k]==ref[k] for k in
                ('cache_budget','package','index','head','demand','torch_version','cuda')) and
                [r['memory'][k] for k in ('gpu_reserved','ram_reserved')]==ref['cache_budget'],
                'scores, sources or memory enforcement differ')
            groups.add(r['group']);stats=[]
            for j,(s,old_s,vs) in enumerate(zip(r['steps'],ref['steps'],(ids[:8],ids[8:9],ids[9:]),strict=True)):
                c=s['counts'];t=s['ledger'];ot=old_s['ledger'];warm=on and h==4 and j!=0
                check_calls(s['calls'],h,'down',j)
                require(s['calls']==old_s['calls'] and s['ids']==old_s['ids']==vs and
                    s['active_kv']==old_s['active_kv']==262144*(8+j) and s['elapsed_ns']>0
                    and all(t.get(k)==ot.get(k) for k in ('prefix','policy','columns','phase','row_io','head_io','members'))
                    and not t['fallback_projections'] and not c.get('fallback_projections',0)
                    and old_s['occupied'][0]==s['occupied'][0] and s['occupied'][1]==forecast['base_ram_bytes']+
                        (forecast['residual_ram_bytes'] if on else 0)
                    and s['head_h2d']==old_s['head_h2d']==HEAD and s['embedding_h2d']==old_s['embedding_h2d']==16384*len(vs)
                    and t['completed']==t['charged']==c['ssd_physical']==ot['charged']-(CREDIT if warm else 0)
                    and t['combined_charged']==t['charged']+t['row_io']['charged']+t['head_io']['charged']<=CAP
                    and s['process_read']>=c['ssd_physical'] and c['requests']==old_s['counts']['requests']
                    and c['weight_h2d']==old_s['counts']['weight_h2d'],'invalid native traffic, route, KV or residency')
                stats.append(dict(process_read=s['process_read'],occupied=s['occupied'],physical=c['ssd_physical'],
                                  elapsed_ns=s['elapsed_ns'],ram_hits=c['ram_hits'],h2d=c['weight_h2d']))
            runs.append(r['steps'])
            cases.append(dict(layout=layout,report=sha256_file(d/'run.json'),scores=r['scores'],host_peak=r['peak'],steps=stats))
        pairs=[[compare(x,y,h,j) for j,(x,y) in enumerate(zip(runs[i],runs[k],strict=True))]
               for i,k in ((0,1),(3,2))]
        hosts[h]=dict(cases=cases,pairs=pairs)
    save(a.out/'audit.json',dict(source=LIVE,index=PRED,panel=PANEL,build=build,hosts=hosts))


def text_audit(a):
    import numpy as np
    from mlp_text_check import emitted
    _,build=identity(a.root)
    bound(a.root/'isolated/audit.json',a.traffic_proof)
    prior=a.prior/'text';gold=read(bound(prior/'text-proof.json',TEXT_GOLD))
    groups=set();hosts={}
    for h in (2,4):
        witness=gold['cases'][str(h)];p=prior/f'h{h}'
        old_events=[json.loads(v) for v in bound(p/'events.jsonl',witness['events']).read_text().splitlines()]
        tokens=emitted(old_events,h);old=old_events[-1]['result']
        scores=np.load(bound(p/'gold.npy',witness['dense_scores']),allow_pickle=False)
        require(scores.shape==(7,32000) and np.isfinite(scores).all()
            and scores[3:].argmax(-1).tolist()==tokens==witness['tokens'],'wrong independent greedy decisions')
        cases=[]
        for i,layout in enumerate(ORDER):
            d=a.out/f'h{h}-{i}-{layout}';r=read(d/'text.json')
            events=[json.loads(v) for v in bound(d/'events.jsonl',r['events']).read_text().splitlines()]
            on=layout=='second';result=events[-1]['result'];cut=CREDIT if on and h==4 else 0
            require(emitted(events,h)==tokens==r['tokens'] and r['host']==h and r['second_ram'] is on
                and r['group'] not in groups and r['probe']==[0,2,0] and not r['oom'] and 0<r['peak']<=h<<30
                and r['pages']>0 and r['library']==build['binary'] and r['package']==gold['package']
                and result.get('second_stage_ram',False) is on and all(result[k]==old[k] for k in
                ('embedding_rows','output_head','token_ids','continuation','ram_layout','prompt_groups')),
                'wrong text history, profile or process boundary')
            groups.add(r['group'])
            for j,(v,w) in enumerate(zip(result['read_steps'],old['read_steps'],strict=True)):
                expected=cut if j else 0
                require(w['combined_charged']-v['combined_charged']==w['completed']-v['completed']==expected
                        and [x-y for x,y in zip(w['quotes'],v['quotes'],strict=True)]==[0,expected,expected,expected]
                        and w['row_io']==v['row_io'] and w['head_io']==v['head_io'],'text forward credit differs')
            for phase,num in (('prompt',0),('decode',3)):
                x,y=old['traffic'][phase],result['traffic'][phase]
                require(x['ssd_physical']-y['ssd_physical']==cut*num and x['weight_h2d']==y['weight_h2d']
                    and x['requests']==y['requests'] and y['ram_hits']-x['ram_hits']==(1360*num if cut else 0),
                    'text projection traffic differs')
            cases.append(dict(layout=layout,report=sha256_file(d/'text.json'),events=r['events'],peak=r['peak'],
                    **token_times(r['clock_ns'])))
        gains=[{k:1-cases[y][k]/cases[x][k] for k in ('first_ns','gap_ns','last_ns')}
               for x,y in ((0,1),(3,2))]
        hosts[h]=dict(tokens=tokens,continuation=old['continuation'],cases=cases,paired_reductions=gains)
    save(a.out/'audit.json',dict(build=build,native=a.traffic_proof,dense=TEXT_GOLD,hosts=hosts))


def panel(a):
    identity(a.root);bound(a.prior/'study/audit.json',LIVE);bound(a.prior/'index-spare.json',PRED)
    text=a.mode=='text'
    if text:bound(a.root/'isolated/audit.json',a.traffic_proof);bound(a.prior/'text/text-proof.json',TEXT_GOLD)
    os.umask(0o077);a.out.mkdir(mode=0o700)
    repo=Path(__file__).resolve().parents[1]
    os.environ.update(PYTHONPATH=f'{repo}/src:{repo}/scripts',HF_HUB_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                      OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    for h in (2,4):
        for i,layout in enumerate(ORDER):
            require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip(),'GPU busy')
            d=a.out/f'h{h}-{i}-{layout}';d.mkdir();print(d.name,flush=True)
            env=[f'--setenv={k}={os.environ[k]}' for k in
                 ('PYTHONPATH','HF_HUB_OFFLINE','CUBLAS_WORKSPACE_CONFIG','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS')]
            subprocess.run(['systemd-run','--user','--wait','--collect','--pipe','--expand-environment=no',
                *env,'-p',f'MemoryMax={h}G','-p','MemorySwapMax=0',f'--working-directory={repo}',sys.executable,
                __file__,'text-scope' if text else 'scope',a.root,d,a.prior,a.hold,a.matched,a.index,a.seal,
                '--host',str(h),'--layout',layout],check=True)
    (text_audit if text else audit)(a)


if __name__=='__main__':
    modes=dict(compute=compute,scope=scope,panel=panel,audit=audit,text=panel)
    modes.update({'text-scope':scope,'text-compute':compute,'text-audit':text_audit})
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=modes)
    for k in ('root','out','prior','hold','matched','index','seal'):p.add_argument(k,type=Path)
    p.add_argument('--host',choices=(2,4),type=int);p.add_argument('--layout',choices=('base','second'))
    p.add_argument('--traffic-proof',help='sealed SHA-256 of the completed native panel (text study)')
    a=p.parse_args();modes[a.mode](a)
