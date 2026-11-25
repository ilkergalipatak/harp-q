"""Matched read-only QD1 control for the authenticated historical Mistral extent geometry."""
import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import median

from audit_memory_envelope import RECEIPT_SHA, bound, read
from harpq.chunk_container import ChunkedContainerReader
from harpq.extent_runs import replay_time
from harpq.integrity import sha256_file

TRACE_SHA='4e366b4d8e41ac43218ff481e221fadea526c3ac2713376651696a1cf7fe2b48'
NAMES=('base.pack','refine-1.pack','refine-2.pack')
ORDER=('native','fio','fio','native')*2
PHYSICAL=4048015360
EXTENTS=6328
PACKETS=25311


def bind_extents(packets, extents):
    packets=iter(packets)
    for file,offset,size in extents:
        members=[];covered=0
        while covered<size:
            p=next(packets,None)
            if p is None or len(members)==4 or p[:2]!=(file,offset+covered) or not 0<p[2]<=p[3]:
                raise ValueError('extent does not match ordered constituent packets')
            members.append(p);covered+=p[3]
        if not 2<=len(members)<=4 or covered!=size:raise ValueError('wrong extent length')
        yield members
    if next(packets,None) is not None:raise ValueError('leftover packets')


def paired_ratios(times):
    if len(times)!=8 or not all(math.isfinite(t) and t>0 for t in times):raise ValueError('missing replay')
    ratios=[]
    for i in range(0,8,2):
        pair=dict(zip(ORDER[i:i+2],times[i:i+2],strict=True))
        ratios.append(pair['fio']/pair['native'])
    return dict(ratios=ratios,median=median(ratios),**{'pass':min(ratios)>=.75})


def geometry(trace,weights):
    report=read(bound(trace/'extent.json',TRACE_SHA))
    paths={str(weights/n):i for i,n in enumerate(NAMES)}
    def requests(n):
        with bound(trace/f'warm-{n}.iolog',report['iolog'][str(n)]).open() as f:
            for line in f:
                bits=line.split()
                if len(bits)==4 and bits[1]=='read':
                    yield paths[bits[0]],int(bits[2]),int(bits[3])
    receipt=read(bound(weights.parent/'receipt.json',RECEIPT_SHA))
    bound(weights/'manifest.json',receipt['manifest_sha256'])
    with ChunkedContainerReader(weights) as reader:
        index={(NAMES.index(r.pack_name),r.offset):r for r in reader.records if r.pack_name in NAMES}
        def packets():
            for file,offset,size in requests(1):
                r=index[file,offset]
                if (r.length+4095)//4096*4096!=size or len(r.packet_id.split())!=1:
                    raise ValueError('packet differs from pinned model index')
                yield file,offset,r.length,size,r.crc32c,r.packet_id
        groups=list(bind_extents(packets(),requests(4)))
    all_packets=list(itertools.chain.from_iterable(groups))
    if (len(groups),len(all_packets),sum(p[3] for p in all_packets))!=(EXTENTS,PACKETS,PHYSICAL):
        raise ValueError('wrong frozen model forward')
    return groups


def write_plan(trace,weights,out):
    groups=geometry(trace,weights)
    with out.open('x') as f:
        for members in groups:
            print(members[0][0],len(members),*(x for p in members for x in p[1:]),file=f)


def audit(trace,weights,out):
    # Re-derive the exact plan consumed by the executable, not just its size.
    groups=geometry(trace,weights)
    lines=(' '.join(map(str,(m[0][0],len(m),*(x for p in m for x in p[1:]))))+'\n' for m in groups)
    with (out/'plan').open() as f:
        if any(a!=b for a,b in itertools.zip_longest(lines,f)):raise ValueError('changed native trace')
    logical=sum(p[2] for m in groups for p in m)
    times=[];digests=[]
    for i,kind in enumerate(ORDER,1):
        path=out/f'{i}-{kind}.json';raw=read(path);digests.append(sha256_file(path))
        if kind=='native':
            if (raw['physical'],raw['process_read_bytes'],raw['logical'],raw['packets'],raw['extents'])!=(
                    PHYSICAL,PHYSICAL,logical,PACKETS,EXTENTS):raise ValueError('native trace did not complete')
            times.append(raw['elapsed_ns']/1e6)
        else:
            if (raw['fio version']!='fio-3.36' or len(raw['jobs'])!=1
                    or raw['global options']['allow_file_create']!='0'):raise ValueError('wrong fio configuration')
            times.append(replay_time(raw['jobs'][0],str(trace/'warm-4.iolog'),PHYSICAL,EXTENTS))
    return dict(order=ORDER,times_ms=times,physical=PHYSICAL,logical=logical,decision=paired_ratios(times),
                jobs=digests,model_trace=TRACE_SHA,plan=sha256_file(out/'plan'),binary=sha256_file(out/'replay'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','audit'))
    for k in ('trace','weights','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    if a.mode=='prepare':write_plan(a.trace,a.weights,a.out/'plan')
    else:
        data=audit(a.trace,a.weights,a.out)
        with (a.out/'audit.json').open('x') as f:json.dump(data,f,sort_keys=True,allow_nan=False)
        print(data['decision'])
