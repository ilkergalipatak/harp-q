"""Blind mixed-role precision quality. Verify every active stage on its actual parent."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from audit_rank_budget import read
from audit_w2_first import BANK
from harpq import mixtral_wsl as wsl
from harpq.lazy_experts import bound_bytes
from harpq.w2_first import size,unwrap,decode
from harpq.w2_sparse import unpage
from harpq.w4_activation import CATALOG,TIERS,tier_mode
from native_w2_first import SIDE
from qgroup_study import GPU
from score_ffn_floor import Layer,run
from score_w2_first import expand
from contextlib import ExitStack

def family(bank,side,variants,*,include_down_base=False):
    old=read(bank/'manifest.json',BANK)['matrices'];sx=read(side/'manifest.json',SIDE)['matrices']
    class R(Layer):
        def __init__(self):
            super().__init__();self.routes={k:{} for k in TIERS}
        def load(self,n,m,root,crc,fit):
            if n not in fit:return super().load(n,m,root,crc,fit)
            r,c=m['shape'];down=n.endswith('.down_proj');o=old[n];mode_names=('t4','t6','t8') if down else ('g2','diag')
            if down and include_down_base:mode_names=('g2',*mode_names)
            seq=('g0','t1','t2','t3') if down else ('g0','t1')
            ws={k:torch.empty((r,c),device='cuda') for k in mode_names}
            pins={k:o['sha'][k] for k in seq}
            if not down:pins['t1']=fit[n]['sha']['diag']
            hashes={k:sha256() for k in seq}
            with ExitStack() as st:
                fs={k:st.enter_context(((variants/'diag' if not down and k=='t1' else bank)/(n+'.'+k)).open('rb')) for k in seq}
                for row in range(0,r,128):
                    parent=bytes(32);parts=[];words=[]
                    for k in seq:
                        blob=fs[k].read(size(c,k));hashes[k].update(blob);p=unwrap(blob,n,row,c,k,parent,crc)
                        parent=sha256(blob).digest();words.append(p);parts.append(torch.from_numpy(np.frombuffer(p,'u1').copy()).cuda())
                    for k in mode_names:
                        depth={'g2':1,'diag':2,'t4':2,'t6':3,'t8':4}[k];out=expand(parts[:depth],'t',c,self.shifts)
                        if not row and n.startswith('model.layers.0.') and not np.array_equal(out.cpu().numpy(),decode(words[:depth],'t',c)):
                            raise ValueError('independent prefix parity')
                        ws[k][row:row+128].copy_(out)
                if any(f.read(1) for f in fs.values()) or any(hashes[k].hexdigest()!=pins[k] for k in seq):raise ValueError('stage identity')
            self.proof[n]=sum(o['sizes'][k] for k in seq)
            if down:
                raw=bound_bytes(side/(n+'.top'),sx[n]['top'],4096);ix,words=unpage(raw,n,BANK,r*c,'top')
                ix=torch.from_numpy(ix.astype('i8')).cuda();ex=torch.from_numpy(words.copy()).view(torch.bfloat16).cuda().float()
                for w in ws.values():w.view(-1)[ix]=ex
                self.proof[n]+=len(raw)
            self.weights[n]=ws
        def linear(self,n,x,arm):
            w=self.weights[n]
            if 'attn' in w:return torch.nn.functional.linear(x,w['attn'])
            k=tier_mode(arm,n);self.routes[arm][n]=k
            return torch.nn.functional.linear(x,w[k])
    return R

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side'):p.add_argument(n,type=Path)
    a=p.parse_args();a.pin=CATALOG
    with wsl.gpu_lock(GPU):run(a,family(a.bank,a.side,a.fit.parent),TIERS,lambda d:d['format']=='B1-T1-ACT-1')
