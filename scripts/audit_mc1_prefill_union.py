"""Only share MBL1 reads for already-ready positions. CPU storage qualification; no GPU clocks."""
import argparse
import json
from pathlib import Path
from hashlib import sha256

from check_mc1_band_queue import LIB, RAW, IO, PACK, NAMES, read, require
from harpq.anchor_packets import frame_size
from harpq.integrity import sha256_file
from harpq.mc1_band_file import fetch
from harpq.mc1_band_queue_receipts import check_bill, ranges
from harpq.mc1_prefill_union import group_wire, row_fingerprints, union_ids

SINGLE='97cb5b4209fab3542ecc867b323bf3b2347fe312b45e05fc305da71c4fbdcfbc'


def routes(layer, key, first, width):
    values = []
    for mask in layer[key][first:first+width]:
        bits = int.from_bytes(bytes.fromhex(mask), 'little')
        require(len(mask)==56 and bits.bit_count()==112)
        values.append([i for i in range(224) if (bits>>i)&1])
    require(len(values)==width)
    return values


def groups():
    for i in range(2):
        for first in (0,12):
            for key in ('dynamic','fixed'):
                for width in (2,4,12):
                    for j in range(first,first+12,width):
                        yield i,j,width,key
            yield i,first,12,'absent'


def worker(a):
    from budget_scope import cgroup
    from harpq.mc1_band_uring import Ring
    from marian_encoder_stage import checksum
    cg=cgroup(1); crc=checksum(a.crc)
    require(sha256_file(a.lib)==LIB and {p.name for p in a.leaves.iterdir()}=={n+'.mbl1' for n in NAMES}
            and {p.name for p in a.pack.parent.iterdir()}=={'manifest.json'})
    raw=read(a.screen,RAW)['layers']; io=read(a.io,IO)['layers']; mats=read(a.pack,PACK)['matrices']
    out=[]
    with Ring(a.lib,64) as queue:
        for i,j,width,key in groups():
            n=NAMES[i]; absent=key=='absent'; d=i+3
            rr=routes(raw[n], 'dynamic' if absent else key, j, width)
            ids=union_ids(rr,224)
            spec=(n,4096,14336,d,mats[n]['sha'][:d]); require(spec[-1]==io[n]['stages'])
            path=a.leaves/(n+('.absent' if absent else '.mbl1'))
            queue.last=None
            parts,reads=fetch(path,spec,io[n]['header'],ids,direct=True,checksum=crc,read_many=queue.read)
            wire=group_wire(parts,rr,4096,14336,absent=absent)
            out.append(dict(group=[i,j,width,key],reads=reads,bill=queue.last,wire_bytes=len(wire),
                            rows=row_fingerprints(wire,width,4096,14336)))
    ev=dict(line.split() for line in (cg/'memory.events').read_text().splitlines())
    peak=int((cg/'memory.peak').read_text())
    require(0<peak<=1<<30 and ev['oom']==ev['oom_kill']=='0')
    return dict(inputs=[RAW,IO,PACK,LIB],groups=out,peak=peak,scope=cg.name,timing=False)


def audit(a):
    v=read(a.raw,a.pin); screen=read(a.screen,RAW)['layers']; singles=read(a.single,SINGLE)
    require(v['inputs']==[RAW,IO,PACK,LIB] and v['timing'] is False and 0<v['peak']<=1<<30)
    gold={(r['layer'],r['j'],r['policy']):r['serial'] for r in singles['rows']}
    sums={}; checked=missing=0
    for row,(i,j,w,k) in zip(v['groups'],groups(),strict=True):
        require(row['group']==[i,j,w,k] and len(row['rows'])==w)
        if k=='absent':
            require(row['wire_bytes']==0 and row['reads']==[] and row['bill'] is None and
                    row['rows']==[sha256(b'').hexdigest()]*w)
            missing+=1; continue
        layer=screen[NAMES[i]]
        # Independent of the worker's list and packing: OR the sealed per-token bitstrings.
        mask=0
        for h in layer[k][j:j+w]: mask |= int.from_bytes(bytes.fromhex(h),'little')
        ids=[n for n in range(224) if (1<<n)&mask]; ext=ranges(ids); bill=row['bill']
        check_bill(bill,ext,64)
        require(row['reads']==[[0,12288],*ext] and row['wire_bytes']==w*4096+len(ids)*65536 and
                row['rows']==[gold[i,idx,k] for idx in range(j,j+w)])
        checked+=w
        key=f'{k}-{w}'; s=sums.setdefault(key,dict(groups=0,positions=0,bands=0,min_bands=224,max_bands=0,
                file=0,wire=0,single_file=0,full_framed_file=0,full_sidecar_file=0,body_ops=0,submits=0))
        s['groups']+=1; s['positions']+=w; s['bands']+=len(ids)
        s['min_bands']=min(s['min_bands'],len(ids)); s['max_bands']=max(s['max_bands'],len(ids))
        s['file']+=12288+bill['bytes']; s['wire']+=row['wire_bytes']; s['single_file']+=w*(12288+112*65536)
        s['full_framed_file']+=32*frame_size(14336,i+2); s['full_sidecar_file']+=12288+224*65536
        s['body_ops']+=bill['cqes']; s['submits']+=bill['submit_calls']
    require(checked==288 and missing==4 and sum(s['groups'] for s in sums.values())==80)
    modeled={}
    for source,first in [('wiki',0),('play',12)]:
        modeled[source]={}
        for w in (1,2,4,12):
            ns=[len(set().union(*routes(screen[f'model.layers.{i}.mlp.down_proj'],'dynamic',j,w)))
                for i in range(32) for j in range(first,first+12,w)]
            modeled[source][w]=dict(groups=len(ns),bands=sum(ns),min=min(ns),max=max(ns),full=ns.count(224))
    return dict(raw=a.pin,single=SINGLE,verified_nonempty=80,absent_groups=missing,row_checks=checked,
                physical=sums,modeled_32=modeled,timing=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('worker')
    for n in ('leaves','pack','screen','io','crc','lib'): p.add_argument(n,type=Path)
    p=sub.add_parser('audit');p.add_argument('raw',type=Path);p.add_argument('pin')
    p.add_argument('screen',type=Path);p.add_argument('single',type=Path)
    a=ap.parse_args(); print(json.dumps((worker if a.mode=='worker' else audit)(a),sort_keys=True,allow_nan=False))
