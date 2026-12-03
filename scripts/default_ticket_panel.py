"""Default glibc only; same candidate, exact parent witness, caps and decision rule."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
import audit_rolling_ticket as prior
from audit_down_loan import cell as down,H,load
import observe_exchange_addresses as obs
from run_rolling_ticket import observed_run


def cell(p,mode,b):
    q=down(p,'early',b);active=mode!='base'
    assert load(p/'wave-mode.json')==dict(mode=mode,allocator=[None,None],layers=864 if active else 0,
                                         terminal=4032 if active else 0,scope=q['scope'])
    q['pins']['wave']=H(p/'wave-mode.json');return q


def witness():
    with patch.object(prior,'cell',cell):
        v=prior.witness()
    # CUPTI must really have emitted *warm* expand events before the guarded first measurement.
    for mode in ('serial','early'):
        p=Path('w.'+mode);a=json.loads((p/'addresses.jsonl').read_text().splitlines()[0])
        with (p/'gpu.tsv').open() as f:
            n=sum(int(line.split()[0])<a[5][0] and line.split()[-1]=='expand' for line in f)
        assert n==9*448
        v['arms'][mode]['warm_expands']=n
    return v


def clock():
    with patch.object(prior,'cell',cell):return prior.clock()


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    if len(sys.argv)==3 and sys.argv[1]=='observe':
        mode=sys.argv[2];assert mode in ('serial','early') and os.environ['HARP_EXCHANGE_GUARDED']=='1'
        with patch.object(obs,'run',lambda block,unused:observed_run(block,mode)):obs.observe(0,warm_cupti=True)
    elif sys.argv[1:]==['witness']:print(json.dumps(witness(),sort_keys=True,allow_nan=False))
    elif sys.argv[1:]==['clock']:print(json.dumps(clock(),sort_keys=True,allow_nan=False))
    elif len(sys.argv)==4 and sys.argv[1]=='cell':
        p=Path(sys.argv[2]);mode,b=p.name.split('.')
        assert b==sys.argv[3];cell(p,mode,int(b))
    else:raise ValueError('unknown default ticket action')
