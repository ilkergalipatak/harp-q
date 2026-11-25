"""Read two immutable, uncapped Nsight captures. Does not submit any GPU work."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from harpq.integrity import sha256_file
from harpq.streamed_transfers import h2d_geometry


PINS={'packet': 'bdebcd634cd8132d024ff76937dcd2c4c0c8af79d22c7a2958895b858a2b666a',
      'extent': '37cb5445266ea2f3060bec33c81935b655af1e3f3df521524f0e19a1f6f11d12'}


def audit(root,lane,folder):
    report=root/'clean-audit.json'
    if sha256_file(report)!=PINS[lane]:raise ValueError('independent baseline report changed')
    ref=json.loads(report.read_bytes())['device'];path=root/folder/'warm.sqlite'
    if sha256_file(path)!=ref['sqlite']:raise ValueError('CUDA capture changed')
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        mem='CUPTI_ACTIVITY_KIND_MEMCPY';cpu='CUPTI_ACTIVITY_KIND_RUNTIME'
        ident=db.execute(f'SELECT DISTINCT globalPid,deviceId,contextId FROM {mem}').fetchall()
        if len(ident)!=1:raise ValueError('expected exactly one process, device and context')
        rows=db.execute(f'''SELECT r.start,m.start,m.end,m.bytes,m.streamId,m.correlationId,
                sk.label,dk.label,s.value,r.returnValue,r.globalTid FROM {mem} m
                JOIN {cpu} r ON r.correlationId=m.correlationId
                JOIN StringIds s ON s.id=r.nameId JOIN ENUM_CUDA_MEM_KIND sk ON sk.id=m.srcKind
                JOIN ENUM_CUDA_MEM_KIND dk ON dk.id=m.dstKind
                WHERE m.copyKind=1 ORDER BY r.start,m.correlationId''')
        # Keep a missing join from removing a slow or unrecognised application transfer.
        data=[];tids=set()
        for *event,src,dst,api,rc,tid in rows:
            if ((src,dst,rc)!=('Pinned','Device',0) or api.split('_v')[0]!='cudaMemcpyAsync'
                    or tid is None):raise ValueError('not a successful pinned async H2D')
            tids.add(tid);data.append(event)
        result=h2d_geometry(data)
        if (result['count'],result['bytes'],result['active_ns'])!=(
                ref['counts']['h2d'],ref['bytes']['h2d'],ref['sum_ns']['h2d']):
            raise ValueError('incomplete or duplicated activity join')
        return dict(**result,host_threads=len(tids),sqlite=ref['sqlite'],baseline=PINS[lane])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('packet','extent','out'):p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args()
    result={k:audit(getattr(a,k),k,sub) for k,sub in [('packet','device'),('extent','device-complete')]}
    with a.out.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
