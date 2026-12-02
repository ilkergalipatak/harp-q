"""Check calibration provenance, per-layer held-out errors and optional local frame identities."""
import argparse,json
from pathlib import Path
from audit_live_funded import check,check_scope
from harpq.block_patch import PAGE,unframe,verdict
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import PACKED
from harpq.w4_activation import FIT


def audit(root,pages=False):
    x=json.loads((root/'result.json').read_text());check_scope(x,set())
    check((x['fit'],x['bank'],x['splits'],x['tokens'])==(FIT,PACKED,[24,8],64)
          and 0<x['host_peak']<=4<<30,'wrong calibration envelope')
    check(set(x['pages'])=={f'L{i:02d}.patch' for i in (0,10,21,31)},'wrong page inventory')
    if pages:
        for name,digest in x['pages'].items():unframe(bound_bytes(root/name,digest,PAGE),int(name[1:3]),PACKED)
    return verdict(x['rows'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--pages',action='store_true')
    p.add_argument('--out',type=Path);a=p.parse_args();raw=json.dumps(audit(a.root,a.pages),sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
