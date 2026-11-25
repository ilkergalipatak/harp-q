"""One cold matched-envelope measurement; must run inside a fresh capped user unit."""
import argparse
from pathlib import Path

from budget_scope import run
from harpq.repaired_envelope import case


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','library','ids'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('arm',choices=('harp','q4','q6'));p.add_argument('host_gib',type=int,choices=(2,4))
    p.add_argument('repeat',choices=('A','B'))
    p.add_argument('--opening',choices=('eager','fast','demand'),help='separate paired native integrity study')
    a=p.parse_args()
    _,ram,native=case(a.host_gib,a.arm)
    vars(a).update(name=f'{a.arm}{a.host_gib}{a.repeat}',cache_ram_mib=ram,repaired_study=True,read_limit_pilot=native,
                   compact_ram=native,sources='extent' if native else None,sustained=False,phases=False)
    if a.opening:
        if not native:p.error('opening modes are native only')
        a.name=f'{a.opening}{a.host_gib}{a.repeat}'
    run(a)
