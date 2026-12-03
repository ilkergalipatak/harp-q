"""Order-reversed full-graph B diagnostic, separate from the eight-input speed panel."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from audit_down_loan import cell,H,load
from audit_ram_exchange import GPU
from wave_copy_probe import control_delta


MODES=('default','fixed','fixed','default')
KNOBS=('MALLOC_MMAP_THRESHOLD_','MALLOC_TRIM_THRESHOLD_')


def checked(root,i):
    p=root/f'{i}.{MODES[i]}';q=cell(p,'early',0);a=load(p/'wave-mode.json')
    assert a==dict(allocator=[None if MODES[i]=='default' else '131072']*2,mode='base',layers=0,terminal=0,scope=q['scope'])
    assert set(q['data'])=={40,41}
    q['pins']['wave-mode.json']=H(p/'wave-mode.json');return q


def launch(root,wv):
    assert H(wv/'external/report.json')=='8b9f573dff7e44d000004a053ce722e7acd2d073845c92e45ee9424c08db2680'
    assert H(wv/'copy-cost.json')=='6849abe0ba36259a15ffa3b5473913615c54b1c125e2dbdfbadaae55110d3abe'
    assert os.environ['CUDA_VISIBLE_DEVICES']==GPU
    for i,m in enumerate(MODES):
        p=root/f'{i}.{m}';p.mkdir(mode=0o700)
        env=dict(os.environ,THIN_HOST_MIB='1536',OMP_WAIT_POLICY='PASSIVE',OMP_DYNAMIC='FALSE')
        for k in (*KNOBS,'MALLOC_ARENA_MAX','GLIBC_TUNABLES'):env.pop(k,None)
        if m=='fixed':env.update(dict.fromkeys(KNOBS,'131072'))
        with (p/'board.csv').open('x') as f:
            mon=sp.Popen(['nvidia-smi','-i',GPU,'--query-gpu=uuid,memory.used','--format=csv,noheader,nounits','-lms','100'],stdout=f)
            try:
                sp.run(['systemd-run','--user','--scope','--quiet','-p','MemoryHigh=1472M','-p','MemoryMax=1536M',
                    '-p','MemorySwapMax=0','--',sys.executable,str(Path(os.environ['RC'])/'reclaim_scope.py'),
                    sys.executable,'-u',str(wv/'run_rolling_ticket.py'),'0','base'],cwd=p,env=env,check=True)
            finally:mon.terminate();mon.wait(timeout=10)
        checked(root,i);print('qualified',i,m,flush=True)


def audit(root):
    cells=[checked(root,i) for i in range(4)]
    assert len({c['scope'] for c in cells})==4
    times=[[c['data'][r][0] for r in (40,41)] for c in cells]
    return dict(order=MODES,rows=[40,41],cells=cells,request_s=times,decision=control_delta(times))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    root=Path(__file__).resolve().parent;wv=Path(os.environ['WV'])
    if sys.argv[1:]==['launch']:
        launch(root,wv)
        with (root/'result.json').open('x') as f:print(json.dumps(audit(root),sort_keys=True,allow_nan=False),file=f)
    elif sys.argv[1:]==['audit']:print(json.dumps(audit(root),sort_keys=True,allow_nan=False))
    else:raise ValueError('launch or audit')
