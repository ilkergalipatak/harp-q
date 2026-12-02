"""Three isolated live requests and an off-device independent local operator witness."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from audit_fallback_history import read
from budget_scope import save
from harpq.anchor_packets import read_matrix
from harpq.down_fallback import fields,reconstruct,unwire
from harpq.down_generation import DOWNS,PACK
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_cell_pack import wire_name
from harpq.rank_budget import FREE
from marian_encoder_stage import checksum
from qualify_down_fallback import TABLE
from study_mistral_admission import FIRST,LAST


def requests(a):
    first=a.root/'first-token-v1'
    cases=[('healthy','installed'),('missing','partial'),('corrupt','damaged')]
    if a.early:
        cases=[(a.early,'early-bank')]
        if a.early=='early':
            b=a.study/'early-bank';b.mkdir(mode=0o700)
            for file in ['catalog.json',*(n+'.mbl1' for n in sorted(set(DOWNS)-{FIRST}))]:
                os.link(first/'installed'/file,b/file)
    for key,bank in cases:
        d=a.study/key;d.mkdir()
        cmd=[sys.executable,'-u',Path(__file__).with_name('run_fallback_history_wsl.py'),d,a.root,
             a.original,a.mc1,a.shared,a.maps,a.probe,a.group,a.rows,a.queue,a.crc,a.kernel,a.band,
             first/'installed',a.table,a.panel,'--arms',FREE,'--dev-row',str(a.row),'--host-gib','2',
             '--early-down-rank','--down-ring',a.ring,'--decode-window',(a.study if a.early else first)/bank]
        if key in ('missing','early','repair'):cmd.append('--capture-gap')
        if key=='repair':cmd.append('--repair-window')
        tokens=[];log=d/'client.log'
        with log.open('xb') as f,subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as proc:
            for line in proc.stdout:
                f.write(line)
                if line.startswith(b'HARPQ_DECODE_ID '):
                    _,p,t,length,h=line.decode('ascii').split();tokens.append([int(p),int(t),int(length),h])
            rc=proc.wait()
        bad=key=='corrupt';res=d/FREE/'result.json'
        if ([t[0] for t in tokens]!=([0,16] if bad else [0,16,17,18,19]) or (rc!=0)!=bad or res.exists()==bad or
                bad and b'incorrect selected band bytes' not in log.read_bytes()):
            raise RuntimeError(log.read_text()[-2000:])
        save(d/'client.json',dict(case=key,bank=bank,tokens=tokens,rc=rc,log=sha256_file(log),
                                  result=None if bad else sha256_file(res)))
        print(key,sha256_file(d/'client.json'),flush=True)


def witness(a):
    key='early' if a.early else 'missing';layer=0 if a.early else 31;name=FIRST if a.early else LAST
    d=a.study/key/FREE;r=json.loads((d/'result.json').read_bytes())
    with np.load(d/'gap.npz',allow_pickle=False) as z:
        if sha256_file(d/'gap.npz')!=r['gap'] or set(z.files)!={f'{p}{s}_{layer}' for p in 'xy' for s in (17,18)}:
            raise ValueError('wrong fallback capture')
        x,y=(np.stack([z[f'{p}{s}_{layer}'] for s in (17,18)]) for p in 'xy')
    if any(z.dtype!=np.float32 or not np.isfinite(z).all() for z in (x,y)) or (x.shape,y.shape)!=((2,14336),(2,4096)):
        raise ValueError('invalid fallback vectors')
    t=unwire(bound_bytes(a.table,TABLE,4096))[2];meta=read(a.mc1/'manifest.json',PACK)['matrices'][name]
    gold=np.empty(y.shape,'f8');xx=x.astype('f8');rows=0
    for row,parts,_ in read_matrix(a.mc1,wire_name(name),meta,2,checksum(a.crc)):
        if row!=rows:raise ValueError('missing stripe')
        gold[:,row:row+128]=xx@reconstruct(*fields(parts,14336),t).astype('f8').T;rows+=128
    if rows!=4096 or not np.allclose(y,gold,rtol=.0002,atol=.0002):raise ValueError('lower-only result changed')
    with (a.study/'gold.npy').open('xb') as f:np.save(f,gold,allow_pickle=False)
    print('gold',sha256_file(a.study/'gold.npy'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True)
    for mode,args in [('run','study root original mc1 shared maps probe group rows queue crc kernel band table panel ring'),
                      ('witness','study mc1 crc table')]:
        b=s.add_parser(mode)
        for k in args.split():b.add_argument(k,type=Path)
        if mode=='run':
            b.add_argument('--early',choices=('early','repair'));b.add_argument('--row',type=int,choices=(0,32),default=0)
        else:b.add_argument('--early',action='store_true')
    a=p.parse_args();(requests if a.action=='run' else witness)(a)
