"""WSL experiment only: private sidecar installation and external first-token receiver."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic_ns

import numpy as np
from audit_fallback_history import read
from budget_scope import cold_private,save
from harpq.anchor_packets import read_matrix
from harpq.down_fallback import fields,reconstruct,unwire
from harpq.down_generation import DOWNS,PACK
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_cell_pack import wire_name
from harpq.sidecar_admission import MISTRAL_BYTES,inventory
from marian_encoder_stage import checksum
from qualify_down_fallback import TABLE
from run_fallback_history_wsl import CAT

MODE='learned-prompt-union'
LAST='model.layers.31.mlp.down_proj'
FIRST='model.layers.0.mlp.down_proj'
ORDER=('whole','selected','selected','whole','selected','whole','whole','selected')


def setup(a):
    cat=read(a.leaves/'catalog.json',CAT)['matrices']
    if set(cat)!=DOWNS or a.study.resolve().parent!=a.root.resolve():raise ValueError('bad fixture root')
    good=a.study/'installed';good.mkdir(mode=0o700)
    shutil.copyfile(a.leaves/'catalog.json',good/'catalog.json')
    for n in cat:shutil.copyfile(a.leaves/(n+'.mbl1'),good/(n+'.mbl1'))
    present,size=inventory(good,cat,MISTRAL_BYTES,'whole')
    save(a.study/'install.json',dict(catalog=CAT,files=present,scanned=size))
    # Fault copies are separate from timed files: never evict, write or link the original bank.
    bad=a.study/'damaged';missing=a.study/'partial';bad.mkdir();missing.mkdir()
    for f in good.iterdir():
        shutil.copyfile(f,bad/f.name)
        if f.name!=LAST+'.mbl1':
            if f.name==FIRST+'.mbl1':shutil.copyfile(f,missing/f.name)
            else:os.link(bad/f.name,missing/f.name)
    with (bad/(FIRST+'.mbl1')).open('r+b') as f:
        for j in range(224):
            addr=12288+j*65536;f.seek(addr);byte=f.read(1);f.seek(addr);f.write(bytes([byte[0]^1]))


def receive(a,key,mode,bank,*,gap=False,damaged=False,timed=False):
    d=a.study/key;d.mkdir()
    pages=cold_private(bank,[bank/(n+'.mbl1') for n in sorted(DOWNS)]) if timed else None
    src=Path(__file__).resolve().parent
    cmd=[sys.executable,'-u',src/'run_fallback_history_wsl.py',d,a.root,a.original,a.mc1,a.shared,
         a.maps,a.probe,a.group,a.rows,a.queue,a.crc,a.kernel,a.band,bank,a.table,a.panel,
         '--arms',MODE,'--host-gib','2','--first-token-admission',mode]
    if gap:cmd+=['--capture-gap']
    tokens=[];admit=[];lines=[]
    start=monotonic_ns()
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as p:
        for line in p.stdout:
            recv=monotonic_ns()
            if line.startswith(b'HARPQ_FIRST_ID '):tokens.append([int(line.split()[1]),recv])
            if line.startswith(b'HARPQ_ADMISSION '):admit.append(line.decode().split()[1:])
            lines.append(line)
        rc=p.wait()
    end=monotonic_ns();log=b''.join(lines)
    with (d/'client.log').open('xb') as f:f.write(log)
    if (len(admit)!=1 or admit[0][0]!=mode or
            (damaged and (not rc or tokens or b'incorrect selected band bytes' not in log or (d/MODE/'result.json').exists())) or
            (not damaged and (rc or len(tokens)!=1))):
        raise ValueError('worker failed: '+log[-1800:].decode(errors='replace'))
    record=dict(mode=mode,pages=pages,start=start,end=end,tokens=tokens,rc=rc,log=sha256(log).hexdigest(),
                scanned=int(admit[0][1]),scan_ns=int(admit[0][2]),files=int(admit[0][3]),
                result=None if damaged else sha256_file(d/MODE/'result.json'))
    if len(admit[0])==5:record['scan_guest']=int(admit[0][4])
    save(d/'client.json',record);print(key,sha256_file(d/'client.json'),flush=True)


def oracle(a,*,witness=False):
    p=a.study/'missing'/MODE;r=read(p/'result.json',sha256_file(p/'result.json'),8<<20)
    with np.load(BytesIO(bound_bytes(p/'gap.npz',r['gap'],2<<20)),allow_pickle=False) as z:
        if set(z.files)!={'x31','y31'}:raise ValueError('wrong fallback layer')
        x,y=z['x31'],z['y31']
    if any(v.dtype!=np.float32 or not np.isfinite(v).all() for v in (x,y)) or (x.shape,y.shape)!=((16,14336),(16,4096)):
        raise ValueError('incomplete capture')
    table=unwire(bound_bytes(a.table,TABLE,4096));meta=read(a.mc1/'manifest.json',PACK)['matrices'][LAST]
    reference=np.empty_like(y,dtype='f8');xx=x.astype('f8');rows=0
    for row,pieces,_ in read_matrix(a.mc1,wire_name(LAST),meta,2,checksum(a.crc)):
        if row!=rows:raise ValueError('missing stripe')
        reference[:,row:row+128]=xx@reconstruct(*fields(pieces,14336),table[2]).astype('f8').T
        rows+=128
    if rows!=4096 or not np.allclose(y,reference,rtol=2e-4,atol=2e-4):raise ValueError('incorrect lower-only GPU output')
    result=dict(result=r['out'],gap=r['gap'],scalars=y.size,max_abs=float(np.abs(y-reference).max()),
                max_normalized=float((np.abs(y-reference)/(.0002+.0002*abs(reference))).max()))
    if witness:
        if json.loads((a.study/'fallback.json').read_bytes())!=result:raise ValueError('nonreproducible oracle')
        with (a.study/'fallback-gold.npy').open('xb') as f:np.save(f,reference,allow_pickle=False)
    else:save(a.study/'fallback.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('setup','qualify','time','witness'))
    for k in ('study','root','original','mc1','shared','maps','probe','group','rows','queue','crc','kernel','band','leaves','table','panel'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    if a.phase=='setup':setup(a)
    elif a.phase=='witness':oracle(a,witness=True)
    elif a.phase=='qualify':
        receive(a,'healthy','selected',a.study/'installed')
        receive(a,'missing','selected',a.study/'partial',gap=True);oracle(a)
        receive(a,'corrupt','selected',a.study/'damaged',damaged=True)
    else:
        for j,mode in enumerate(ORDER):receive(a,f'p{j}',mode,a.study/'installed',timed=True)
