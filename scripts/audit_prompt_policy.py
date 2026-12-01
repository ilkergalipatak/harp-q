"""Seal the 16-ID-only development view; score the chosen arm only on disjoint suffix labels."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import numpy as np

from audit_micro_teacher import require
from audit_micro_wire import GPU,MAP,MANIFEST,verify_admission
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.physical_cohort import PROMPT_DEV,PROMPT_VIEW,prompt_choices,prompt_policy_result

PRIOR='13bf4ddd370cef0319795264567aac6cd140a38c1f23ca049801c3d72c6f1430'


def prepare(dev,dest):
    ids=np.load(BytesIO(bound_bytes(dev,PROMPT_DEV,65536)),allow_pickle=False)
    require(ids.shape==(64,65) and ids.dtype==np.int64)
    with dest.open('xb') as f:np.save(f,ids[:,:16].copy(),allow_pickle=False)
    require(sha256_file(dest)==PROMPT_VIEW)


def audit(d,parent,prefix,score):
    old=json.loads(bound_bytes(parent/'micro/result.json',PRIOR,65536))
    arms=['staticmicro','micro'];hist=[]
    require(sha256_file(parent/'micro-panels/dev.npy')==old['panel']==PROMPT_DEV)
    for job,pin,width,view in [('prompt-choice',prefix,16,PROMPT_VIEW),('prompt-score',score,64,PROMPT_DEV)]:
        v=json.loads(bound_bytes(d/job/'result.json',pin,1<<20));verify_admission(GPU,v['idle'])
        require((v['job'],v['gpu'],v['map'],v['manifest'],v['panel'])==(job,GPU,MAP,MANIFEST,view)
                and 0<v['host_peak']<=4<<30 and v['scope'].startswith('run-')
                and set(v['losses'])==set(arms) and [b['arm'] for b in v['batches']]==arms
                and v['interval'][0]<v['interval'][1])
        events=dict(line.split() for line in v['events'].splitlines());require(events['oom']==events['oom_kill']=='0')
        for b in v['batches']:
            base=next(p for p in old['batches'] if p['arm']==b['arm'])
            require(b['calls']==base['calls']==224 and b['dense_file_bytes']==base['dense_file_bytes']
                    and set(b['selections'])==set(map(str,range(32)))
                    and all(x['pages']==472*64*width for x in b['selections'].values()))
            if job=='prompt-score':
                losses=np.asarray(v['losses'][b['arm']])
                require(b==base and losses.shape==(64,64) and np.isfinite(losses).all() and
                        np.array_equal(losses.mean(1),old['windows'][b['arm']]))
        hist.append(v)
    a,b=hist
    require(a['boot']==b['boot'] and a['scope']!=b['scope'] and a['interval'][1]<b['interval'][0]
            and a['prefix_proof'] is None and b['prefix_proof']==prefix and 'fixed' not in b)
    chosen=prompt_choices(a['losses']['micro'],a['losses']['staticmicro'])
    require(a['fixed']==chosen.tolist() and np.asarray(a['fixed']).dtype==bool)
    dloss,floss=(np.asarray(b['losses'][k])[:,15:] for k in ('micro','staticmicro'))
    return dict(prefix=prefix,score=score,development=PRIOR,boot=a['boot'],suffix=prompt_policy_result(chosen,dloss,floss),
                file_bytes_per_worker=[sum(i['dense_file_bytes'] for i in v['batches']) for v in hist],
                peaks=[v['host_peak'] for v in hist])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);cmd=p.add_subparsers(dest='cmd',required=True)
    prep=cmd.add_parser('prepare');prep.add_argument('dev',type=Path);prep.add_argument('dest',type=Path)
    report=cmd.add_parser('report');report.add_argument('study',type=Path);report.add_argument('parent',type=Path)
    report.add_argument('prefix');report.add_argument('score');a=p.parse_args()
    if a.cmd=='prepare':prepare(a.dev,a.dest)
    else:print(json.dumps(audit(a.study,a.parent,a.prefix,a.score),sort_keys=True,allow_nan=False))
