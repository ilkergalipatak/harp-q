"""Score the two-state W2 codec using *only* the unchanged cheap coarse router."""
import argparse
from pathlib import Path
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import CAL_INPUT
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank'):p.add_argument(n,type=Path)
    p.add_argument('vpin');a=p.parse_args();a.trellis=True;a.phase='trellis-screen';a.pin=CATALOG
    arms=('down60-twopass',)
    with wsl.gpu_lock(GPU):run(a,network(a,arms),arms,lambda d:d['format']=='B1-T1-ACT-1',input_pin=CAL_INPUT)
