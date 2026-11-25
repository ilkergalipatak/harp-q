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
    p.add_argument('--long-opening',action='store_true',help='secondary 2 GiB study, stop at EOS or 32 tokens')
    p.add_argument('--auth-clocks',action='store_true',help='separate diagnostic run; never a release timing')
    p.add_argument('--auth-workers',choices=('serial','helper'),help='release-only comparison, identical demand checks')
    a=p.parse_args()
    _,ram,native=case(a.host_gib,a.arm)
    vars(a).update(name=f'{a.arm}{a.host_gib}{a.repeat}',cache_ram_mib=ram,repaired_study=True,read_limit_pilot=native,
                   compact_ram=native,sources='extent' if native else None,sustained=False,phases=False)
    if a.opening:
        if not native:p.error('opening modes are native only')
        a.name=f'{a.opening}{a.host_gib}{a.repeat}'
    if a.long_opening:
        if a.host_gib!=2 or a.opening not in ('fast','demand'):p.error('long control: only 2 GiB fast vs demand')
        a.sustained=True;a.name='long-'+a.name
    if a.auth_clocks:
        if a.long_opening or a.opening not in ('fast','demand') or a.arm!='harp':
            p.error('authentication clocks require short fast/demand paired runs')
        a.phases=True;a.name='authclock-'+a.name
    if a.auth_workers:
        if a.auth_clocks or a.long_opening or a.opening!='demand' or not native:
            p.error('worker comparison requires short non-diagnostic demand generation')
        a.name=f'auth-{a.auth_workers}{a.host_gib}{a.repeat}'
    run(a)
