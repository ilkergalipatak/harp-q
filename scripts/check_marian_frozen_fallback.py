"""Cross-architecture check of unchanged W4 table, using Marian's own upper-stage arithmetic."""
import argparse,json,os
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_marian_bands import SEAL
from budget_scope import cgroup,save
from harpq.anchor_packets import decode_stripe,frame_size,unframe
from harpq.down_fallback import fields,reconstruct,unwire
from harpq.lazy_experts import bound_bytes
from harpq.marian_assets import REVISION
from harpq.marian_frozen_fallback import screen
from marian_encoder_stage import checksum as native_checksum
from qualify_down_fallback import TABLE
from screen_k_attest import CRC
from harpq.integrity import sha256_file

def worker(a):
    cg=cgroup(1)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or sha256_file(a.crc)!=CRC:raise ValueError('CPU-only; known CRC')
    seal=json.loads(bound_bytes(a.seal,SEAL,1<<20));tab=unwire(bound_bytes(a.table,TABLE,4096))[2]
    if seal['revision']!=REVISION or len(seal['frames'])!=6:raise ValueError('wrong Marian')
    checksum=native_checksum(a.crc);rows=[];counts=[]
    for i in range(6):
        want=[]
        for k in ('original','w4','w6'):
            n=f'{k}-{i}.npy';arr=np.load(BytesIO(bound_bytes(a.oracle/n,seal['oracle'][n],5<<20)),allow_pickle=False)
            if arr.shape!=(512,2048) or arr.dtype!=np.float32 or not np.isfinite(arr).all():raise ValueError('oracle')
            want.append(np.ascontiguousarray(arr.T))
        scores=np.zeros((8,3));nc=0;n=f'fc2_{i}'
        with ExitStack() as stack:
            files=[stack.enter_context((a.pack/f'{n}.{j}').open('rb')) for j in range(3)]
            for s in range(16):
                parts=[];parent=bytes(32)
                for j,f in enumerate(files):
                    b=f.read(frame_size(512,j));part=unframe(b,n,128*s,512,j,parent,checksum)
                    parent=sha256(b).digest()
                    if parent.hex()!=seal['frames'][i][j][s]:raise ValueError('unexpected frame')
                    parts.append(part)
                w,old,upper=[a0[128*s:128*(s+1)] for a0 in want]
                if old.tobytes()!=decode_stripe(parts[:2],512).tobytes() or upper.tobytes()!=decode_stripe(parts,512).tobytes():
                    raise ValueError('wrong packed parent or Marian W6')
                cand=reconstruct(*fields(parts[:2],512),tab)
                g=w.reshape(-1,128);scale=(np.abs(g).max(1,keepdims=True)/7).astype('f2').astype('f4')
                code=np.rint(np.abs(g)/np.where(scale>0,scale,1)).clip(0,7).astype('u1')
                independent=np.copysign(scale*tab[code],g).reshape(w.shape)
                if cand.tobytes()!=independent.tobytes():raise ValueError('signed parent interpretation')
                scores[s//2]+=[np.square(w.astype('f8')-v).sum() for v in (old,cand,upper)]
                nc+=int(np.count_nonzero(cand!=old))
            if any(f.read(1) for f in files):raise ValueError('trailing frames')
        rows.append(scores.tolist());counts.append(nc)
    save(a.out,dict(table=TABLE,seal=SEAL,rows=rows,changed=counts,weights=6*512*2048,scope=cg.name,
                    peak=int((cg/'memory.peak').read_text()),events=dict(s.split() for s in (cg/'memory.events').read_text().splitlines())))

def audit(raw,pin):
    v=json.loads(bound_bytes(raw,pin,65536))
    if ((v['seal'],v['table'],v['weights'])!=(SEAL,TABLE,6291456) or not 0<v['peak']<=1<<30 or
        any(v['events'][k]!='0' for k in ('oom','oom_kill')) or len(v['changed'])!=6 or
        any(not 0<n<=1048576 for n in v['changed'])):raise ValueError('invalid run')
    g=screen(v['rows']);old=[];new=[]
    for layer in v['rows']:
        for selected in range(8):
            old.append(sum(row[2 if i==selected else 0] for i,row in enumerate(layer)))
            new.append(sum(row[2 if i==selected else 1] for i,row in enumerate(layer)))
    if (sum(b<a for a,b in zip(old,new))!=g['improved'] or
        abs(100*(sum(new)/sum(old)-1)-g['pooled_pct'])>1e-10):raise ValueError('independent reconstruction')
    return dict(**g,raw=pin,weights=v['weights'],table=TABLE)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    w=sub.add_parser('worker')
    for k in ('seal','oracle','pack','table','crc','out'):w.add_argument(k,type=Path)
    r=sub.add_parser('audit');r.add_argument('raw',type=Path);r.add_argument('pin');a=p.parse_args()
    if a.mode=='worker':worker(a)
    else:print(json.dumps(audit(a.raw,a.pin),sort_keys=True,allow_nan=False))
