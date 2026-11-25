"""Negative control: identical total bytes and prefixes, false per-matrix attribution."""
import argparse
from pathlib import Path
from unittest.mock import patch
import audit_kv_shift as audit_module


def check(a):
    source=a.budget/'shiftEarly/native.json';read=audit_module.read
    def swapped(path):
        obj=read(path)
        if path==source:
            rows=obj['steps'][3]['records']
            # Only mutate the in-memory decoded copy. Sum, cost, group and
            # native prefix are intact; one different matrix pays for the read.
            candidates=[row for row in rows if row[3]>=4096 and row[0].endswith('.q_proj')]
            candidates[0][3]-=4096;candidates[1][3]+=4096
        return obj
    with patch.object(audit_module,'read',side_effect=swapped):
        try:audit_module.audit(a)
        except ValueError as err:
            if str(err)!='a different matrix paid for the requested transfer':raise
        else:raise RuntimeError('false equal-byte attribution was accepted')
    print('rejected conserved 4096-byte misattribution; raw files unchanged')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','budget','library'):p.add_argument('--'+k,type=Path,required=True)
    check(p.parse_args())
