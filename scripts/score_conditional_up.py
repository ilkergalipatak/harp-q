"""New train-only language panel. The final ID per window is inaccessible here."""
import argparse
from pathlib import Path
import numpy as np
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import VBANK,SIZE,CAL_INPUT,REPL_INPUT,DEPTH,open_book,up_vectors
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import PACKED
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import run
from score_leaf_ladder import ladder
from score_learned_bands import dev
from score_v4_bank import engine

def corrected(a):
    tab=open_book(bound_bytes(a.table,a.table_pin,SIZE),a.table_pin)
    class E(engine(a)):
        def __init__(self):
            super().__init__();self.tab=dev(tab.astype('f4'))
            self.extra_receipt.update(conditional=a.table_pin,conditional_file_bytes=SIZE)
        def save_up_bodies(self,parts):
            self.up_bodies=parts
        def up_residual(self,k,body):
            i,j,s=up_vectors(self.up_bodies[k],body,128,4096)
            w=self.tab[dev(i).long(),dev(j).long()]*dev(s)[:,None]
            if not k and not np.array_equal(w.cpu().numpy(),tab[i,j].astype('f4')*s[:,None]):
                raise ValueError('conditional independent decode')
            return w.reshape(128,4096)
    return E


def coverage(a):
    class E(engine(a)):
        def __init__(self):
            super().__init__();self.routes={k:{} for k in DEPTH}
            self.extra_receipt.update(final_witness_arm='deep112',position=[0,16])
        def allocation(self,arm):return DEPTH[arm]
        def ranks_for_receipt(self,rank):return rank[0,16].byte()
    return E


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank','refit'):p.add_argument(k,type=Path)
    p.add_argument('arm',choices=('scalar','v4','conditional','coverage'));p.add_argument('input_pin')
    p.add_argument('--table',type=Path);p.add_argument('--table-pin');a=p.parse_args()
    if (a.input_pin not in (CAL_INPUT,REPL_INPUT) or (a.arm=='conditional')!=bool(a.table and a.table_pin)
            or (a.input_pin==REPL_INPUT and a.arm=='conditional')
            or (a.arm=='coverage' and a.input_pin!=REPL_INPUT)):raise ValueError('wrong blind arm')
    a.vpin=VBANK;a.pin=CATALOG;a.refit_pin=PACKED;a.ladder=True;a.isolate=False
    with wsl.gpu_lock(GPU):
        e={'scalar':ladder,'conditional':corrected,'v4':engine,'coverage':coverage}[a.arm](a)
        arms=tuple(DEPTH) if a.arm=='coverage' else ('wide30' if a.arm=='scalar' else 'v4',)
        run(a,e,arms,lambda d:d['format']=='B1-T1-ACT-1',input_pin=a.input_pin)
