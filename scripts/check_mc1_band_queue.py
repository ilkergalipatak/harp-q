"""Queue qualification in a weights-restricted WSL view, or portable reduction of its native receipts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from harpq.integrity import sha256_file
from harpq.mc1_band_device import leaf_wire
from harpq.mc1_band_file import fetch
from harpq.mc1_band_queue_receipts import check_bill,ranges
from probe_mc1_band_file import RAW
from qualify_mc1_band_device import CASES,IO,NAMES
from screen_mc1_down_bands import PACK, read, require

LIB='116e2afd504abe317d17b13b9ed04b68e99d29a7478741b697ad0f7e11c56c3e'


def plan(prior):
    for i,n in enumerate(NAMES):
        for j,k in CASES:
            mask=prior['layers'][n]['dynamic' if k=='missing' else k][j]
            ids=np.flatnonzero(np.unpackbits(np.frombuffer(bytes.fromhex(mask),'u1'),bitorder='little')).tolist()
            require(len(ids)==112 and len(mask)==56)
            yield i,n,j,k,ids


def worker(a):
    from budget_scope import cgroup
    from harpq.mc1_band_uring import Ring
    from marian_encoder_stage import checksum
    cg=cgroup(1);crc=checksum(a.crc)
    require(sha256_file(a.lib)==LIB and {p.name for p in a.leaves.iterdir()}=={n+'.mbl1' for n in NAMES})
    require({p.name for p in a.pack.parent.iterdir()}=={'manifest.json'})
    prev=read(a.prior,RAW);io=read(a.io,IO)['layers'];mats=read(a.pack,PACK)['matrices']
    rows=[]
    with Ring(a.lib,1) as one,Ring(a.lib,64) as bulk:
        queues={'1':one,'64':bulk}
        for i,n,j,k,ids in plan(prev):
            d=i+3;v=io[n];spec=(n,4096,14336,d,mats[n]['sha'][:d])
            require(spec[-1]==v['stages'] and d==v['depth'])
            missing=k=='missing'
            f=a.leaves/(n+('.absent' if missing else '.mbl1'))
            ext=[] if missing else v['cases'][2*j+(k=='fixed')]['reads']
            parts,rr=fetch(f,spec,v['header'],ids,direct=True,checksum=crc)
            require([list(x) for x in rr]==ext and list(parts)==([] if missing else ids))
            serial=leaf_wire(parts,4096,14336)
            row=dict(layer=i,j=j,policy=k,serial=sha256(serial).hexdigest(),bytes=len(serial),queues={})
            for key in (queues if len(rows)%2==0 else reversed(queues)):
                q=queues[key];q.last=None
                got,reads=fetch(f,spec,v['header'],ids,direct=True,checksum=crc,read_many=q.read)
                candidate=leaf_wire(got,4096,14336)
                require(got==parts and candidate==serial and reads==rr)
                row['queues'][key]=dict(wire=sha256(candidate).hexdigest(),bill=q.last)
            rows.append(row)
    peak=int((cg/'memory.peak').read_text())
    ev=dict(line.split() for line in (cg/'memory.events').read_text().splitlines())
    require(0<peak<=1<<30 and ev['oom']==ev['oom_kill']=='0')
    return dict(lib=LIB,prior=RAW,io=IO,pack=PACK,scope=cg.name,peak=peak,rows=rows,timing=False)


def audit(a):
    v=read(a.raw,a.pin);prior=read(a.prior,RAW)
    require((v['lib'],v['prior'],v['io'],v['pack'],v['timing'])==(LIB,RAW,IO,PACK,False) and
            len(v['rows'])==100 and 0<v['peak']<=1<<30)
    sums={k:dict(sqes=0,cqes=0,submit_calls=0,wait_calls=0,bytes=0,max_batch=0) for k in ('1','64')}
    serial_ops=selected=0
    for row,(i,n,j,k,ids) in zip(v['rows'],plan(prior),strict=True):
        missing=k=='missing'
        require((row['layer'],row['j'],row['policy'])==(i,j,k) and row['bytes']==(0 if missing else 7344128)
                and len(bytes.fromhex(row['serial']))==32 and set(row['queues'])==set(sums))
        ext=[] if missing else ranges(ids)
        serial_ops+=len(ext);selected+=not missing
        for key,arm in row['queues'].items():
            require(arm['wire']==row['serial'])
            bill=arm['bill']
            if missing:
                require(bill is None and arm['wire']==sha256(b'').hexdigest())
                continue
            check_bill(bill,ext,int(key))
            for field in sums[key]:
                if field=='max_batch':sums[key][field]=max(sums[key][field],bill[field])
                else:sums[key][field]+=bill[field]
    require(selected==96 and sums['1']['submit_calls']==serial_ops and sums['1']['bytes']==selected*7340032)
    return dict(raw=a.pin,selected=selected,missing=4,serial_body_preads=serial_ops,metadata_preads_per_arm=selected,
                total_file_bytes_per_arm=selected*12288+sums['1']['bytes'],queues=sums,
                factor=sums['1']['submit_calls']/sums['64']['submit_calls'],
                advance=10*sums['64']['submit_calls']<=sums['1']['submit_calls'],timing=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='action',required=True)
    p=sub.add_parser('worker')
    for n in ('leaves','pack','prior','io','crc','lib'):p.add_argument(n,type=Path)
    p=sub.add_parser('audit');p.add_argument('raw',type=Path);p.add_argument('pin');p.add_argument('prior',type=Path)
    args=ap.parse_args()
    print(json.dumps((worker if args.action=='worker' else audit)(args),sort_keys=True,allow_nan=False))
