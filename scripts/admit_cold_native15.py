"""Conditional native resource-only challenge. Row 4 is not a timing-panel observation."""
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
from audit_down_loan import H,load
from audit_ram_exchange import GPU
from budget_scope import cold_private
from reclaim_trial import scope_result


def gate(root):
    v=load(root/'report.json');q=load(root/'external/report.json')
    assert all(v['comparisons'][k]['pass'] for k in ('base','serial'))
    assert q['parent']==H(root/'report.json') and q['comparison']['pass']


def audit(root):
    gate(root)
    p=root/'native15';r=load(p/'receipt.json');scope=load(p/'scope.json')
    assert r['purpose']=='resource-only' and 'ms' not in r and not r.get('replication')
    assert (r['period'],r['row'],r['layers'],r['gpu'],r['envelope'])==(0,4,15,GPU,[1536<<20,0])
    assert H(p/'raw.f32')==r['raw'] and H(p/'native.log')==r['log'] and H(p/'board.csv')==r['board']
    assert int((p/'cold-pages').read_text())==1066514 and scope['status']==0
    assert re.findall(r'offloaded (\d+)/33 layers to GPU',(p/'native.log').read_text())==['15']
    assert scope['after']['scope']==r['scope'] and scope['before']['scope']==r['scope']
    hosts=scope_result(scope['before'],scope['after'])
    board=[v.split(', ') for v in (p/'board.csv').read_text().splitlines()]
    assert board and all(u==GPU and m.isdecimal() for u,m in board)
    peak=max(int(m) for _,m in board);assert peak==r['peak']
    return dict(parent=H(root/'external/report.json'),board=peak,host=hosts,scope=r['scope'],
                qualifies=not hosts['over'] and peak<=2560,raw=r['raw'],
                pins={n:H(p/n) for n in ('receipt.json','scope.json','native.log','board.csv','cold-pages')})


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    root=Path.cwd();gate(root)
    if sys.argv[1:]==['launch']:
        assert os.environ['CUDA_VISIBLE_DEVICES']==GPU
        gg=Path(os.environ['ROOTR'])/'mistral-external-history-v1/private/q4.gguf'
        assert H(gg)=='5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32'
        p=root/'native15';p.mkdir(mode=0o700)
        with (p/'cold-pages').open('x') as f:print(cold_private(gg.parent,[gg]),file=f)
        env=dict(os.environ,G=str(gg),THIN_HOST_MIB='1536',OMP_WAIT_POLICY='PASSIVE',OMP_DYNAMIC='FALSE')
        for k in ('MALLOC_ARENA_MAX','MALLOC_TRIM_THRESHOLD_','MALLOC_MMAP_THRESHOLD_','GLIBC_TUNABLES'):env.pop(k,None)
        py=sys.executable
        sp.run(['systemd-run','--user','--scope','--quiet','-p','MemoryHigh=1472M','-p','MemoryMax=1536M','-p','MemorySwapMax=0',
                '--',py,str(Path(os.environ['RC'])/'reclaim_scope.py'),py,str(root/'run_thin_qfour.py'),
                '0','4','--step-io','--admit-15'],cwd=p,env=env,check=True)
        with (p/'admission.json').open('x') as f:print(json.dumps(audit(root),sort_keys=True),file=f)
    elif sys.argv[1:]==['audit']:print(json.dumps(audit(root),sort_keys=True))
    else:raise ValueError('expected launch or audit')
