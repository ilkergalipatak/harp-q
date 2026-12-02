"""Measure the eight fit actions, or execute one already sealed mask on calibration A."""
import argparse
from pathlib import Path
from harpq import mixtral_wsl as wsl
from harpq.block_codec_fit import ARMS,INPUT,use_bit
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import run
from score_trellis_roles import mixed


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','alternate'):p.add_argument(n,type=Path)
    p.add_argument('alt_pin');p.add_argument('--mask',type=int);a=p.parse_args()
    fit=a.mask is None;pol={k:1<<i for i,k in enumerate(ARMS[1:])} if fit else {'frozen':a.mask}
    if not fit and not 1<=a.mask<=255:raise ValueError('no eligible fit')
    pol={'base':0,**pol};a.vpin=VBANK;a.phase='codec-map';a.pin=CATALOG
    with wsl.gpu_lock(GPU):
        class M(mixed(a,tuple(pol),lambda k,n:use_bit(pol[k],n))):
            def __init__(self):
                super().__init__();self.extra_receipt.update(codec_masks=pol,rule='eight-block-role-bits-v1')
            def linear(self,n,x,k):
                y=super().linear(n,x,k)
                if n.endswith(('.mlp.up_proj','.mlp.down_proj')):
                    self.routes[k][n]='tc' if use_bit(pol[k],n) else 'v4'
                return y
        run(a,M,tuple(pol),lambda d:d['format']=='B1-T1-ACT-1',input_pin=INPUT if fit else CAL_INPUT,input_rows=32 if fit else 64)
