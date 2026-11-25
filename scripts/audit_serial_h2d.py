"""Historical per-copy service rate, not client wall time or whole-runtime throughput."""
import argparse
import json
from pathlib import Path
from audit_h2d_geometry import audit,capture
from harpq.integrity import sha256_file
from harpq.streamed_transfers import copy_rate_gate,serial_copy_sizes

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('packet','trials','out'):p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args();src=audit(a.packet,'packet','device');runs=[];digests=[]
    for i in (1,2,3):
        db=a.trials/f'trial-{i}.sqlite';result,threads,rows=capture(db)
        serial_copy_sizes(rows,result)
        if src['host_threads']!=1 or threads!=1:raise ValueError('unexpected submitter threads')
        runs.append(result);digests.append(sha256_file(db))
    result=dict(reference=src,isolated=runs,captures=digests,binary=sha256_file(a.trials/'replay'),
                order_file=sha256_file(a.trials/'sizes.txt'),gate=copy_rate_gate(src,runs))
    with a.out.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
