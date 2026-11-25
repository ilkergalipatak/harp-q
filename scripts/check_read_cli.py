"""Actual offline text CLI, independent streams, exact boundary and no-token refusals."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from budget_scope import save
from harpq.integrity import sha256_file


def run(a):
    a.out.mkdir(mode=0o700)
    env=dict(os.environ,HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    common=[sys.executable,str(Path(__file__).with_name('generate_packed.py')),'--model','tiny','--assets',str(a.tiny),
            '--cache-mib','0','256','--compact-ram','--reuse-stage-source','--stream','--max-new-tokens','4']
    texts=['The sky is','The sun is'];limit=537788416
    def call(name,prompts,args,lib=None,fail=None):
        d=a.out/name;d.mkdir()
        use_extent=a.extents and not lib
        command=common+(['--extent-reads'] if use_extent else [])+['--library',str(lib or a.library)]+[v for t in prompts for v in ('--prompt',t)]+args
        with (d/'stdout').open('x') as out,(d/'stderr').open('x') as err:
            code=subprocess.run(command,stdout=out,stderr=err,env=env,timeout=180).returncode
        events=[json.loads(line) for line in (d/'stdout').read_text().splitlines()]
        if fail is not None:
            if code==0 or events or fail not in (d/'stderr').read_text():raise ValueError('bad CLI refusal: '+name)
            return None
        if code:raise ValueError('CLI failed: '+name)
        if use_extent and events[-1].get('result',events[-1]).get('direct_source')!='extent':
            raise ValueError('not the extent reader')
        return events
    args=['--aligned-read-budget-bytes',str(limit),'--eligible-prefixes','2','3']
    solo=[]
    def check_steps(steps):
        if [s['prefix'] for s in steps]!=[2,3,3,3] or any(
            s['completed']!=s['charged'] or s['charged']!=limit or s['fallback_projections'] for s in steps):
            raise ValueError('unexpected exact-boundary trajectory')
    for i,t in enumerate(texts):
        rows=call('solo'+str(i),[t],args)
        result=rows[-1]['result'];check_steps(result['read_steps'])
        tokens=[r['id'] for r in rows[:-1]]
        if result['token_ids']!=tokens or len(tokens)!=4:raise ValueError('single stream events')
        solo.append(tokens)
    rows=call('joint',texts,args+['--cohort-width','2'])
    result=rows[-1];check_steps(result['read_steps'])
    if ([r['token_ids'] for r in result['requests']]!=solo or
        any([x['id'] for x in rows[:-1] if x['request']==i]!=solo[i] for i in (0,1))):
        raise ValueError('joint budget changed independent histories')
    call('one-byte-short',texts[:1],['--aligned-read-budget-bytes',str(limit-1),'--eligible-prefixes','2','3'],
         fail='no eligible complete prefix')
    call('explicit-conflict',texts[:1],args+['--prefix','2'],fail='not allowed')
    call('unsupported-library',texts[:1],args,lib=a.old,fail='lacks aligned weight read-limit support')
    legacy=call('fixed-legacy',texts[:1],['--prefix','2'],lib=a.old)
    if legacy[-1]['result']['token_ids']!=[278,4046,29889,13]:raise ValueError('legacy default changed')
    save(a.out/'report.json',dict(tokens=solo,steps=result['read_steps'],library=sha256_file(a.library),
                                  legacy_library=sha256_file(a.old),limit=limit))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('out','tiny','library','old'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--extents',action='store_true',help='exercise new transport, leaving legacy controls unmodified')
    run(p.parse_args())
