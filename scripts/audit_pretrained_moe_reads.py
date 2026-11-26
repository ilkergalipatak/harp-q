"""Check every demand-stage payload read in the real first block against the dense oracle's routes."""
import argparse
from itertools import chain
import json
import mmap
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from audit_mixtral_block import audit as block_parity
from audit_mixtral_traffic import inventory, verify_trace
from check_routed_experts import require
from harpq.checkpoint_block import checkpoint_calls
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.moe_demand import GROUPS, group_options
from harpq.moe_open_trace import audit_reads


def routed_packet_plan(prefix, rows, layouts, packets):
    """Three prefill positions share the union; the decode position gets only its own two experts."""
    if type(prefix) is not int or not 1 <= prefix <= 4 or len(rows) != 4:
        raise ValueError('expected W2–W8 and four dense router decisions')
    for pos, routing in ((0, rows[:3]), (3, rows[3:])):
        yield ('harpq_moe_begin', prefix, pos)
        for name, _ in checkpoint_calls(routing):
            for stage in range(prefix):
                for chunk in range(layouts[name].chunk_count):
                    yield packets[name, stage, chunk]
        yield ('harpq_moe_end', prefix, pos)


def audit(a):
    d=a.demand/'package'
    # Recheck both roots' exact receipt; no synthetic oracle or mismatched native library.
    receipt=json.loads(bound_bytes(d/'receipt.json',a.receipt_sha,65536))
    bound_bytes(a.baseline/'package/receipt.json',a.receipt_sha,65536)
    group_options(d,a.receipt_sha,'demand-stage',a.pin)
    report=json.loads((a.demand/'stream/report.json').read_bytes())
    require(report['opening']=='demand-stage' and report['demand_set']==a.pin and report['protect_current'] is True,
            'wrong native opening or guard')
    parity=block_parity(SimpleNamespace(package=d,receipt_sha=a.receipt_sha,kind='pretrained',library=a.library,
                         stream=a.demand/'stream',oracle=a.baseline/'oracle',original=a.baseline/'original'))
    layouts,packets=inventory(d,receipt)
    routes={p:np.load(a.baseline/'oracle'/f'p{p}-top2.npy',allow_pickle=False).tolist() for p in range(1,5)}
    with (a.demand/'direct.trace').open() as f:
        verify_trace(f,chain.from_iterable(routed_packet_plan(p,rows,layouts,packets) for p,rows in routes.items()))
    opens=dict.fromkeys(GROUPS,0);sizes={};tables={}
    for group in GROUPS:
        manifest=json.loads((d/group/'manifest.json').read_bytes())
        sizes[group]={entry['name']:entry['size'] for entry in manifest['packs']}
        tables[group]=44+32*manifest['packet_count']
    opens['attention']=4
    for p in routes:
        for group,num in zip(GROUPS[1:],parity['prefixes'][p]['opens'],strict=True):opens[group]+=num
    # The syscall observer surrounds inference only; the independent oracle and sealer may read all experts.
    with (a.demand/'sync.trace').open() as f:
        sync=audit_reads(f,root=d,sizes=sizes,opens=opens,tables=tables,mode='demand')
    pages=sum((f.stat().st_size+mmap.PAGESIZE-1)//mmap.PAGESIZE for f in d.rglob('*') if f.is_file())
    require(pages==int((a.demand/'cold-pages').read_text()) and pages>0,'wrong cold corpus')
    direct_packets=sum(c['requests'] for row in report['data'].values() for step in row['steps'] for c in step['calls'])
    return dict(parity=parity,table_pin=a.pin,library=sha256_file(a.library),cold_pages=pages,
                dense_routes=routes,direct_packets=direct_packets,synchronous=sync,
                trace_sha256={k:sha256_file(a.demand/(k+'.trace')) for k in ('direct','sync')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('baseline','demand','library','output'):p.add_argument('--'+key,type=Path,required=True)
    for key in ('receipt-sha','pin'):p.add_argument('--'+key,required=True)
    a=p.parse_args();result=audit(a)
    with a.output.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
    print('matched direct packets:',result['direct_packets'],'synchronous pack bytes:',result['synchronous']['pack_bytes'])
