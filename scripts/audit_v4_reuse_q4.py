"""Replay a conventional 22-position control against both already-audited V4 waves."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_live_funded import check
from audit_v4_reuse_physical import stats
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission
from harpq.qconfirm import check_placement
from harpq.v4_serial_control import reduce_steps
from measure_reuse_q4 import GPU,IDS

EXE='f7742cd0072e35c2b76151ca35f78c6b221855e01c49c5ebd3c8352cd922ed49'


def audit(root):
    scores=None;seen=set();cells={}
    for wave,g in [('a',2),('a',4),('b',4),('b',2)]:
        path=root/f'reuse-q4-{wave}-{g}'
        o=json.loads((path/'result.json').read_text())
        check(o['scope'].startswith('run-') and o['scope'] not in seen and o['gib']==g and o['ids']==IDS
              and o['exe']==EXE and o['gpu']==GPU and o['pages']==1066514
              and 0<o['host_peak']<=g<<30,'external identity or budget')
        seen.add(o['scope']);verify_admission(GPU,o['idle'])
        ev=dict(v.split() for v in o['events'].splitlines());check(ev['oom']==ev['oom_kill']=='0','external OOM')
        check(sha256_file(path/'scores.f32')==o['scores'] and sha256_file(path/'control.log')==o['log']
              and (scores is None or scores==o['scores']),'external score or log changed')
        scores=o['scores'];z=np.fromfile(path/'scores.f32','<f4').reshape(22,32000)
        log=(path/'control.log').read_text();check_placement({'gpu_layers':14},14,log)
        check('found 1 CUDA devices:' in log and 'NVIDIA GeForce RTX 4090' in log,'wrong external device')
        clock=reduce_steps([tuple(map(int,line.split()[1:])) for line in log.splitlines()
                            if line.startswith('reuse_step ')],z)
        pair='live' if wave=='a' else 'repeat';hp=root/f'reuse-{pair}-{g}-1/data'
        h=json.loads((hp/'result.json').read_text())
        check(h['ids']==IDS and sha256_file(hp/'scores.npy')==h['scores'] and h['scope'] not in seen,'V4 pair')
        seen.add(h['scope']);hm=stats([x['ns'] for x in h['steps'][16:]])
        cells[f'{wave}-{g}']=dict(q4_ms=clock,h_ms=hm,h_over_q4=(np.array(hm)/clock).tolist(),
                                 host_peak=o['host_peak'],q4_scores=scores)
    return cells


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--out',type=Path)
    a=p.parse_args();raw=json.dumps(audit(a.root),sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
