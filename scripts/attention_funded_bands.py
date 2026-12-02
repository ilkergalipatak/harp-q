"""Quality factorial or isolated W6 primary with attention stage four absent."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear,silu
from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import decode_stripe,read_matrix
from harpq.attention_funding import GROUPS,attention_depth
from harpq.learned_bands import GATE_INPUT,PACKED
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import INPUT,run
from score_learned_bands import engine
from score_mistral_anchor import PacketLinear
from seven_gain_study import selection


def variant(a,arms):
    class E(engine(a)):
        def __init__(self):
            super().__init__();self.routes={arm:{} for arm in arms}
            self.extra_receipt['attention']={arm:{} for arm in arms}
        def load(self,n,m,root,crc,fit):
            if n in fit:return super().load(n,m,root,crc,fit)
            depths=sorted({attention_depth(arm,n) for arm in arms});r,c=m['shape']
            ws={j:torch.empty((r,c),device='cuda') for j in depths};total=0
            for row,parts,sz in read_matrix(root,n,m,max(depths),crc):
                if len(parts)!=max(depths):raise ValueError('missing planned attention stage')
                for j in depths:
                    v=PacketLinear.expand(self,parts[:j],c);ws[j][row:row+128]=v
                    if not row and not np.array_equal(v.cpu().numpy(),decode_stripe(parts[:j],c)):raise ValueError('attention prefix oracle')
                total+=sz
            if total!=sum(m['size'][:max(depths)]):raise ValueError('wrong attention traffic')
            self.weights[n]=ws;self.proof[n]=total
        def linear(self,n,x,arm):
            w=self.weights[n];count=GROUPS[arm];i=int(n.split('.')[2]);key=f'L{i:02d}_'
            if '.self_attn.' in n:
                j=attention_depth(arm,n);self.extra_receipt['attention'][arm][n]=j;return linear(x,w[j])
            if n.endswith('gate_proj'):
                y=linear(x,w['diag']);self.gate=silu(y);self.routes[arm][n]='diag';return y
            if n.endswith('up_proj'):
                self.routes[arm][n]=count
                if count==112:return linear(x,w['hi'])
                cheap=linear(x,w['lo']);self.mask,ids=selection(cheap,self.gate,self.orders['coact'],count)
                y=torch.where(self.mask,linear(x,w['hi']),cheap)
                if arm=='w6-23':
                    self.witness[key+'routes']=ids.byte().cpu().numpy()
                    for k,t in [('x',x),('gate',self.gate),('up',y)]:self.witness[key+k]=t[0,16].cpu().numpy().copy()
                return y
            self.routes[arm][n]='paired-'+arm
            if count==112:return linear(x,w['hi'])
            y=linear(x,w['lo'])+linear(x*self.mask,w['hi']-w['lo'])
            if arm=='w6-23':
                for k,t in [('dx',x),('down',y)]:self.witness[key+k]=t[0,16].cpu().numpy().copy()
            return y
    return E


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','refit'):p.add_argument(n,type=Path)
    p.add_argument('--gate',action='store_true');p.add_argument('--restricted',action='store_true')
    a=p.parse_args();a.refit_pin=PACKED;a.pin=CATALOG;a.isolate=False
    arms=('w6-23',) if a.restricted else tuple(GROUPS)
    with wsl.gpu_lock(GPU):run(a,variant(a,arms),arms,lambda d:d['format']=='B1-T1-ACT-1',input_pin=GATE_INPUT if a.gate else INPUT)
