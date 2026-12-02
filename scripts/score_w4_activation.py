"""Blind score of four equal-byte W4 paths, exclusively from authenticated frames."""
import argparse
from contextlib import ExitStack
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
from native_w2_first import SIDE
from fit_w4_activation import ARMS,GRAM
from qgroup_study import GPU
from score_ffn_floor import Layer,run
from score_w2_first import expand

ALL=('old',*ARMS)
def layer(bank,side,variants):
    src=read(bank/'manifest.json',BANK)['matrices'];sx=read(side/'manifest.json',SIDE)['matrices']
    class R(Layer):
        def __init__(self):
            super().__init__();self.routes={k:{} for k in ALL}
        def load(self,n,m,root,crc,fit):
            if n not in fit:return super().load(n,m,root,crc,fit)
            r,c=m['shape'];v=fit[n];o=src[n]
            if v['shape']!=[r,c] or o['shape']!=[r,c] or v['size']!=o['sizes']['t1']:raise ValueError('catalog')
            paths={'g0':bank/(n+'.g0'),'old':bank/(n+'.t1'),**{k:variants/k/(n+'.t1') for k in ARMS}}
            pins={k:v['sha'][{'old':'t1'}.get(k,k)] for k in paths};hs={k:sha256() for k in paths}
            if pins['g0']!=o['sha']['g0'] or pins['old']!=o['sha']['t1']:raise ValueError('base chain identity')
            ws={k:torch.empty((r,c),device='cuda') for k in ALL}
            with ExitStack() as st:
                fs={k:st.enter_context(p.open('rb')) for k,p in paths.items()}
                for row in range(0,r,128):
                    f=fs['g0'].read(size(c,'g0'));hs['g0'].update(f);base=unwrap(f,n,row,c,'g0',bytes(32),crc)
                    parent=sha256(f).digest();bd=torch.from_numpy(np.frombuffer(base,'u1').copy()).cuda()
                    for k in ALL:
                        f=fs[k].read(size(c,'t1'));hs[k].update(f);body=unwrap(f,n,row,c,'t1',parent,crc)
                        y=expand([bd,torch.from_numpy(np.frombuffer(body,'u1').copy()).cuda()],'t',c,self.shifts)
                        if not row and n.startswith('model.layers.0.') and not np.array_equal(decode([base,body],'t',c),y.cpu().numpy()):
                            raise ValueError('independent decoded stripe')
                        ws[k][row:row+128].copy_(y)
                if any(f.read(1) for f in fs.values()) or any(hs[k].hexdigest()!=pins[k] for k in hs):raise ValueError('incomplete or wrong stage')
            patch=0
            if n.endswith('.down_proj'):
                raw=bound_bytes(side/(n+'.top'),sx[n]['top'],4096);idx,words=unpage(raw,n,BANK,r*c,'top')
                j=torch.from_numpy(idx.astype('i8')).cuda();exact=torch.from_numpy(words.copy()).view(torch.bfloat16).cuda().float()
                for w in ws.values():w.view(-1)[j]=exact
                patch=len(raw)
            self.weights[n]=ws;self.proof[n]=o['sizes']['g0']+len(ALL)*v['size']+patch
        def linear(self,n,x,arm):
            w=self.weights[n]
            if 'attn' in w:return torch.nn.functional.linear(x,w['attn'])
            self.routes[arm][n]=2
            return torch.nn.functional.linear(x,w[arm])
    return R

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side'):p.add_argument(n,type=Path)
    p.add_argument('pin');a=p.parse_args()
    with wsl.gpu_lock(GPU):
        run(a,layer(a.bank,a.side,a.fit.parent),ALL,lambda d:(d['format'],d['base'],d['side'],d['gram'])==('B1-T1-ACT-1',BANK,SIDE,GRAM))
