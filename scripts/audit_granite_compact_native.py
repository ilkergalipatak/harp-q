"""Audit isolated native Granite HQGC0001 workers against both sealed full-model cohorts."""
import argparse
import json
import os
from pathlib import Path
import re
from uuid import UUID
from admit_granite_gate8_clock import replay
from audit_granite_full64 import reference_inputs,worker
from audit_granite_full64_ahead import numerical_gate
from audit_granite_pair import ledger
from audit_marian_bands import GPU,read,require
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission
from qualify_granite_compact_native import CAT,CONTROL,PANELS,PINS,PRIOR


def reuse_exact(source,target,seal):
    """Only for portable replay, outside the worker and after sealing candidate outputs."""
    require(sha256_file(source)==seal,'old output is not identical to sealed candidate')
    if not target.exists():os.link(source,target)
    require(sha256_file(target)==seal,'different existing output in replay destination')


def arm_receipt(current,previous,period_sha):
    require(isinstance(period_sha,str) and re.fullmatch('[0-9a-f]{64}',period_sha),'missing period digest')
    for field in ('decode_reads_file_h2d','reads_file_h2d'):
        calls,file,h2d=current[field];old_calls,old_file,old_h2d=previous[field]
        require((calls,h2d)==(old_calls,old_h2d) and 0<file<old_file,
                'expected unchanged selected reads/DMA and fewer file bytes')
    require(current['device_peak']==previous['device_peak'],'changed native engine allocation')
    return dict(**current,old_decode_reads_file_h2d=previous['decode_reads_file_h2d'],period=period_sha)


def audit(d,ctx,pin,*,portable=False):
    roster=d/'workers.sha256';require(sha256_file(roster)==pin,'wrong compact worker roster')
    seals=ledger(roster);exe='build/native/cuda/harpq_granite_full';budgets=('tight','wide')
    require(set(seals)=={'compact.idx','control.log',*(f'{b}/{exe}' for b in budgets),
            *(p+'/input/prompts.txt' for p in PANELS),
            *(f'{p}/{b}/{s}' for p in PANELS for b in budgets for s in ('idle.json','q-serial/period.json'))},
            'incomplete native study')
    for name,h in seals.items():require(sha256_file(d/name)==h,'changed '+name)
    require(seals['compact.idx']==CAT and (d/'control.log').read_text()==CONTROL,'catalog or integrity qualification')
    groups=set();end=0;boot=None;arms={}
    for i,p in enumerate(PANELS):
        old=ctx/PRIOR[i];prior,common=replay(old,PINS[i],bool(i))
        require(prior['exact'] and seals[p+'/input/prompts.txt']==common['input/prompts.txt'],'different panel')
        inputs=reference_inputs(old,common,'confirmation' if i else True)
        for b in budgets:
            label=b+'/q-serial';path=f'{p}/{label}';directory=d/path
            idle=read(d/p/b/'idle.json',seals[f'{p}/{b}/idle.json']);verify_admission(GPU,idle['gpu'])
            epoch=str(UUID(idle['boot']));require(boot in (None,epoch),'machine boot changed');boot=epoch
            key=label+'/period.json';h=seals[p+'/'+key];r=read(directory/'period.json',h)
            previous=prior['workers'][label];base=read(old/key,previous['period'])
            require(all(r[k]==base[k] for k in ('inputs','history_sha','prompt_sha','scores','routes','map_sha')),
                    'compact worker differs from sealed framed outputs')
            if portable:
                for name,k in (('scores.bin','scores'),('routes.bin','routes')):
                    reuse_exact(old/label/name,directory/name,r[k])
            pins=common|{key:h,b+'/'+exe:seals[b+'/'+exe]}
            x,_,_=worker(d/p,b,'q-serial',pins,inputs,compact=True)
            require(json.loads((directory/'scope.json').read_text())=={k:r[k] for k in ('group','host_cap','swap','exe')}
                    and [s for s in (directory/'native.log').read_text().splitlines() if s.startswith('GNCERT')]
                    ==['GNCERT HQGI0001 208936'],'worker admission or native catalog')
            lo,hi=r['interval_ns'];group=r['group']
            require(group.startswith('run-') and end<=lo<hi and group not in groups,'overlap or reused worker')
            groups.add(group);end=hi
            arms[path]=arm_receipt(x,previous,h)
    return dict(exact=numerical_gate(arms.values(),True),workers=arms,scopes=len(groups),latency=False,
                worker_roster=pin,positions=64,requests_per_arm=10,scored_decode_per_arm=384,cohorts=list(PINS))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path);p.add_argument('context',type=Path);p.add_argument('roster_sha')
    p.add_argument('--reuse-identical-local-outputs',action='store_true')
    a=p.parse_args()
    print(json.dumps(audit(a.study,a.context,a.roster_sha,portable=a.reuse_identical_local_outputs),
                     sort_keys=True,allow_nan=False))
