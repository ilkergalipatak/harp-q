"""Match host budget, serial history and sampled board footprint of V4 and smaller Q4."""
import argparse
import csv
import json
from pathlib import Path
import re
import numpy as np
from audit_live_funded import check
from audit_v4_hot_path import BASE
from audit_v4_reuse_physical import stats
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission
from harpq.v4_board import board_peak
from harpq.v4_serial_control import reduce_steps
from measure_reuse_q4 import GPU,IDS

ORDER='a-4-H a-4-Q a-2-Q a-2-H b-2-H b-2-Q b-4-Q b-4-H'.split()


def audit(d,prior):
    scopes=set();end='';scores=None;cells={}
    setup=(d/'hot-board/toolchain.log').read_text()
    check('/private/q4.gguf: OK' in setup,'unverified Q4 weights')
    exes=re.findall(r'^([a-f0-9]{64})  /[^\n]+/hot-control10$',setup,re.M)
    check(exes==['d67de0b6119dfa235a0280362afe0c90ea9b1e0ad85c6f25dc8e9f57f85e1c4a']
          and exes==[sha256_file(d/'hot-control10')],'wrong external executable')
    for key in ORDER:
        w,gb,arm=key.split('-');g=int(gb);is_q=arm=='Q'
        with (d/f'hot-board/{key}.csv').open() as f:board=board_peak(list(csv.reader(f,skipinitialspace=True)),GPU)
        check(end<board['first'],'overlapping monitors');end=board['last']
        path=d/f'hot-q10-{w}-{g}' if is_q else d/f'reuse-board-{w}-{g}-1/data'
        o=json.loads((path/'result.json').read_text());verify_admission(GPU,o['idle'])
        ev=dict(s.split() for s in o['events'].splitlines())
        check(o['ids']==IDS and o['gpu']==GPU and ev['oom']==ev['oom_kill']=='0' and o['scope'].startswith('run-')
              and o['scope'] not in scopes and 0<o['host_peak']<=g<<30 and o['gib']==g,'scope or GPU')
        scopes.add(o['scope'])
        if is_q:
            log=(path/'control.log').read_text()
            check(o['exe']==exes[0] and o['pages']==1066514 and sha256_file(path/'control.log')==o['log']
                  and sha256_file(path/'scores.f32')==o['scores'] and scores in (None,o['scores'])
                  and re.findall(r'offloaded (\d+)/33 layers to GPU',log)==['10'] and 'found 1 CUDA devices:' in log
                  and 'NVIDIA GeForce RTX 4090' in log,'wrong Q4 placement or scores')
            scores=o['scores'];z=np.fromfile(path/'scores.f32','<f4').reshape(22,32000)
            ms=reduce_steps([tuple(map(int,line.split()[1:])) for line in log.splitlines()
                             if line.startswith('reuse_step ')],z)
        else:
            bp=prior/f'reuse-repeat-{g}-1/data/result.json';check(sha256_file(bp)==BASE[g],'wrong original V4')
            b=json.loads(bp.read_text())
            check(all(o[k]==b[k] for k in ('pool','scores','traces','cache','bank','hot','cap','kernel','frame_bytes'))
                  and sha256_file(path/'scores.npy')==b['scores'] and 0<o['reserved']<=o['cap'],'V4 changed')
            ref=json.loads((d/f'reuse-ring-{w}-{g}-1/data/result.json').read_text())
            for pos,(s,t) in enumerate(zip(o['steps'],ref['steps'],strict=True)):
                check(all(s[k]==t[k] for k in ('parents','gate_calls','valid')) and
                      all(x[1:]==y[1:] and x[0][4:]==y[0][4:] for x,y in zip(s['ring'],t['ring'],strict=True))
                      and (pos<16 or s['proc']==t['proc']),'board replay changed I/O')
            ms=stats([v['ns'] for v in o['steps'][16:]])
        cells[key]=dict(ms=ms,host_peak=o['host_peak'],board=board)
    pairs={}
    for w in 'ab':
        for g in (2,4):
            h,q=[cells[f'{w}-{g}-{a}'] for a in 'HQ']
            pairs[f'{w}-{g}']=dict(h_over_q4=(np.array(h['ms'])/q['ms']).tolist(),
                q_no_larger=q['board']['peak_mib']<=h['board']['peak_mib'])
    return dict(cells=cells,pairs=pairs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('prior',type=Path)
    p.add_argument('--out',type=Path);a=p.parse_args();raw=json.dumps(audit(a.root,a.prior),sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
