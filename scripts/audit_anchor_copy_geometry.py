"""Check capture against the independent 32-layer execution order and each real host budget."""
import argparse,json
from pathlib import Path
from audit_anchor_fence import PRIOR,MANIFEST,GPU
from harpq.integrity import sha256_file
from harpq.anchor_fence_grade import copy_summary,upload_sequence
from harpq.anchor_residency import choose_slots
from harpq.lazy_experts import bound_bytes
from harpq.mistral_spec import PROJECTIONS
from harpq.mixtral_wsl import verify_admission


def audit(file,prior,manifest,table):
    receipt=json.loads(file.read_bytes());sha=json.loads(bound_bytes(prior,PRIOR,65536))['placement']
    idx=json.loads(bound_bytes(manifest,MANIFEST,1<<20))['matrices']
    plan=dict(zip(sorted(idx),bound_bytes(table,sha,224),strict=True))
    order=[f'model.layers.{i}.{suffix}' for i in range(32) for suffix in PROJECTIONS]
    seq=[upload_sequence(idx,plan,choose_slots(idx,plan,512<<20,m<<20),order) for m in (384,2304)]
    verify_admission(GPU,receipt['idle']);ev=dict(v.split() for v in receipt['events'].splitlines())
    if (seq[0]!=seq[1] or (len(seq[0]),sum(seq[0]))!=(197,4807000064) or
            (receipt['gpu'],receipt['prior'],receipt['table'])!=(GPU,PRIOR,sha) or
            not receipt['scope'].startswith('run-') or receipt['host_limit']!=2<<30 or
            not 0<receipt['peak']<=receipt['host_limit'] or receipt['swap'] or any(ev[k]!='0' for k in ('max','oom','oom_kill'))):
        raise ValueError('wrong geometry, provenance or memory scope')
    return dict(capture=sha256_file(file),calls=len(seq[0]),bytes=sum(seq[0]),isolated=copy_summary(receipt,seq[0]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('file','prior','manifest','table'):p.add_argument(k,type=Path)
    a=p.parse_args();print(json.dumps(audit(a.file,a.prior,a.manifest,a.table),sort_keys=True,allow_nan=False))
