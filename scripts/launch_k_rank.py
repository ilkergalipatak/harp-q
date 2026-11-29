"""Keep rank probe labels and actual truncated arms physically separate."""
import argparse,json
from pathlib import Path
from launch_k_fill import launch
from harpq.lazy_experts import bound_bytes
from run_k_rank import SEAL

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('parent','study','pack_study','selection','lib'):p.add_argument(n,type=Path)
    p.add_argument('hidden',nargs=3,type=Path);p.add_argument('--admission')
    a=p.parse_args();arms=('fit','half','probe')
    if a.admission:
        gate=json.loads(bound_bytes(a.study/'mechanism.json',a.admission,65536))
        if gate['seal']!=SEAL or gate['advance'] is not True:raise ValueError('rank mechanism gate is closed')
        arms=('full','base','learned')
    launch(a,arms,'scripts/run_k_rank.py','.krank')
