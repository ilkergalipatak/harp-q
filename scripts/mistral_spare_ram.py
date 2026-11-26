"""Index-only counterfactual; no new cache implementation, payload read or speed estimate."""
import argparse
from pathlib import Path

from budget_scope import save
from embedding_row_pilot import WEIGHTS, require
from harpq.chunk_container import ChunkedContainerReader
from harpq.repaired_envelope import PACKAGE, DEMAND_TABLE
from mlp_stream_pilot import bound, read

LIVE='c659897f20d16a51a5345fe23b2f1ddb57d2c9be65f3ced858b1a5b4bb5ff1a9'


def aligned(n,unit):return (n+unit-1)//unit*unit


def estimate(rows,gpu_slots,ram_bytes):
    """(matrix, chunk, base size, optional second size), stable catalog order tie-breaks."""
    require(len(rows)==len({(name,i) for name,i,_,_ in rows}) and gpu_slots>=0 and ram_bytes>=0 and
            all(b>0 and (s is None or s>0) for _,_,b,s in rows),'duplicate or invalid chunk')
    ranked=sorted(rows,key=lambda r:(-r[2],r[0],r[1]))
    gpu=min(len(rows),gpu_slots);used=resident=0
    for _,_,n,_ in ranked[gpu:]:
        span=aligned(n,64)
        if used+span<=ram_bytes:resident+=1;used+=span
    residual_used=extra=0;credits=[]
    if gpu+resident==len(rows):
        for _,_,_,n in sorted((r for r in rows if r[3] is not None),key=lambda r:(-r[3],r[0],r[1])):
            span=aligned(n,64)
            if used+residual_used+span<=ram_bytes:
                extra+=1;residual_used+=span;credits.append(aligned(n,4096))
    return dict(chunks=len(rows),gpu_bases=gpu,ram_bases=resident,base_ram_bytes=used,
                free_after_bases=ram_bytes-used,residual_slots=extra,residual_ram_bytes=residual_used,
                aligned_read_credit=sum(credits))


def inspect(root):
    audit=read(bound(root/'audit.json',LIVE));bound(WEIGHTS/'receipt.json',PACKAGE)
    with ChunkedContainerReader(WEIGHTS/'weights',trusted_demand_sha256=DEMAND_TABLE) as rd:
        sizes={(r.metadata['matrix_id'],r.metadata['chunk_index'],r.stage):r.length for r in rd.records}
        rows=[]
        for k,i,stage in sizes:
            if stage:continue
            require(rd.available(k,0,i),'unavailable base')
            rows.append((k,i,sizes[k,i,0],sizes[k,i,1] if rd.available(k,1,i) else None))
    result={}
    for h,ram in ((2,256),(4,1280)):
        pairs=audit['hosts'][str(h)]['cases'];plan=estimate(rows,4608,ram<<20)
        for i,case in enumerate(pairs):
            d=root/f'h{h}-{i}-{case["lane"]}';native=read(bound(d/'run.json',case['report']))
            require(native['cache_budget']==[1152<<20,ram<<20] and
                    all(s['occupied'][1]==plan['base_ram_bytes'] for s in native['steps']) and
                    all((s['counts']['gpu_hits'],s['counts']['ram_hits'])==(plan['gpu_bases'],plan['ram_bases'])
                        for s in native['steps'][1:]),'base occupancy or warm hit counts disagree with native')
        result[h]=plan
    return dict(source='metadata-only counterfactual, not measured traffic',package=PACKAGE,
                native=LIVE,table=DEMAND_TABLE,hosts=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('native_study',type=Path)
    p.add_argument('new_output',type=Path);a=p.parse_args();save(a.new_output,inspect(a.native_study))
