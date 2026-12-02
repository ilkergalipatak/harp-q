"""Matched real V4 up purchases by depth. No BF16 shards or future cache state."""
import argparse
from pathlib import Path
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.split_purchase import INPUT_C
from harpq.v4_role_strata import up_transfer
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank'):p.add_argument(n,type=Path)
    p.add_argument('phase',choices=('upshift-screen','upshift-confirm'));a=p.parse_args();a.pin=CATALOG;a.vpin=VBANK
    arms=('base','early','late')
    with wsl.gpu_lock(GPU):
        run(a,network(a,arms,up_transfer,group_width=128),arms,lambda d:d['format']=='B1-T1-ACT-1',
            input_pin=CAL_INPUT if a.phase.endswith('-screen') else INPUT_C)
