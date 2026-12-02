"""Each arm has its own causal state; neither labels nor calibration summaries are mounted."""
import argparse
from pathlib import Path
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.down_sensitivity import modes,use_alt
from harpq.w4_activation import CATALOG


def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','alternate'):p.add_argument(n,type=Path)
    p.add_argument('alt_pin');p.add_argument('direction',choices=('add','remove'));return p.parse_args(argv)


if __name__=='__main__':
    from qgroup_study import GPU
    from score_ffn_floor import run
    from score_trellis_roles import mixed
    a=arguments()
    a.vpin=VBANK;a.phase='sensitivity';a.pin=CATALOG
    class M(mixed(a,modes(),lambda k,n:use_alt(k,n,a.direction))):
        def __init__(self):
            super().__init__();self.extra_receipt.update(direction=a.direction,rule='replace-complete-down-v1')
        def linear(self,n,x,k):
            y=super().linear(n,x,k)
            if n.endswith('.mlp.down_proj'):self.routes[k][n]='tc' if use_alt(k,n,a.direction) else 'v4'
            return y
    with wsl.gpu_lock(GPU):run(a,M,modes(),lambda d:d['format']=='B1-T1-ACT-1',input_pin=CAL_INPUT)
