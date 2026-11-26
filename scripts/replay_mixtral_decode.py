"""Replay original top-2 identities, not original activations/weights, at the full W6 expert shape."""
import argparse
from pathlib import Path
import subprocess
import sys
from budget_scope import save
from check_routed_experts import read,require
from expert_guard_pilot import audit,oracle,worker
from harpq.integrity import sha256_file

TRACE='a759ad89a218571c857d8cd3eb0c22c351110f51c4675dcdadfc2e52f003d1cd'


def run(a):
    require(sha256_file(a.proof)==TRACE,'foreign trace');source=read(a.proof)['sources']
    if a.mode!='run':
        pairs=source[a.task]['first_layer_zero'];require(len(pairs)==16,'unexpected fixture')
        if a.mode=='worker':worker(a,routes=pairs)
        elif a.mode=='oracle':oracle(a,routes=pairs)
        else:audit(a,routes=pairs,tiers=('gpu',))
        return
    a.out.mkdir(mode=0o700);results={}
    for task in ('xsum','wmt16'):
        base=a.out/task;base.mkdir(mode=0o700)
        for mode,name,flags in (('worker','gpu0',[]),('worker','gpu1',['--guard']),
                                 ('oracle','oracle',[]),('audit','',[])):
            subprocess.run([sys.executable,__file__,mode,a.proof,a.packages,a.meta,a.lib,base/name,
                            '--task',task,*flags],check=True)
        d=read(base/'audit.json');require(d['routes']==source[task]['first_layer_zero'],'wrong witness')
        results[task]=dict(audit=sha256_file(base/'audit.json'),totals=d['totals'],
                           outputs=d['native_vectors'],max_abs=d['dense_max_abs'])
    save(a.out/'receipt.json',dict(trace=TRACE,results=results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('run','worker','oracle','audit'))
    for n in ('proof','packages','meta','lib','out'):p.add_argument(n,type=Path)
    p.add_argument('--task',choices=('xsum','wmt16'));p.add_argument('--guard',action='store_true')
    a=p.parse_args();a.tier='gpu';run(a)
