"""Factorial language oracle: same higher endpoints; real, same-size alternative base frames."""
import argparse
from pathlib import Path
import numpy as np
import torch
from audit_ffn_floor import INPUT,read
from harpq import mixtral_wsl as wsl
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import GATE_INPUT,PACKED
from harpq.midpoint_base import GROUPS,SELECT,TRAIN,applies,replace_words
from harpq.w2_first import decode
from harpq.w2_sparse import unpage
from harpq.w4_activation import CATALOG
from native_w2_first import BANK,SIDE
from qgroup_study import GPU
from score_ffn_floor import run
from score_leaf_ladder import ladder
from score_learned_bands import bases,dev
from score_w2_first import expand


def variant(a,arms):
    meta=read(a.parents/'result.json',a.parent_pin)
    if (meta['bank'],meta['train'])!=(PACKED,TRAIN):raise ValueError('unsealed fit')
    side=read(a.side/'manifest.json',SIDE)['matrices'];cat=read(a.refit/'catalog.json',PACKED,2<<20)['layers']
    class E(ladder(a)):
        def __init__(self):
            super().__init__();self.routes={k:{} for k in arms};self.extra_receipt['base_fit']=a.parent_pin
            if a.phase=='screen' or a.phase.startswith('compose'):
                self.extra_receipt['half_parents']={k:[n for n in sorted(meta['matrices']) if
                    applies(n,a.groups if k=='composed' else [k])] for k in arms}
        def policy(self,arm):return 'wide30'
        def cheap(self,n,w,arm):
            if arm=='composed' or arm in GROUPS:return w['half'] if applies(n,a.groups if arm=='composed' else [arm]) else w['lo']
            return w['lo' if arm=='wide30' else arm]
        def load(self,n,m,root,crc,fit):
            super().load(n,m,root,crc,fit)
            if not n.endswith('down_proj'):return
            p=self.orders['coact'];layer=n.split('.')[2]
            for role in ('up','down'):
                name=n.replace('down_proj',role+'_proj');w=self.weights[name];c=w['lo'].shape[1]
                old,_=bases((a.refit/(name+'.g0')).read_bytes(),name,c,cat[layer][role],crc)
                stats=meta['matrices'][name]
                for arm in (('half',) if a.phase in ('screen','compose','compose-dev','compose-gate') else arms[1:]):
                    path=a.parents/arm/(name+'.g0');v=stats['arms'][arm]
                    parts,_=bases(bound_bytes(path,v['sha'],stats['bytes']),name,c,v['sha'],crc)
                    mat=torch.empty_like(w['lo']);changed=0
                    for j,(orig,raw) in enumerate(zip(old,parts,strict=True)):
                        words=np.frombuffer(raw,'<f2',count=2*c).reshape(2,c)
                        if replace_words(orig,c,*words)!=raw:raise ValueError('changed digits or midpoint')
                        changed+=int(np.count_nonzero(words[1]!=np.frombuffer(orig,'<f2',count=c,offset=2*c)))
                        rows=slice(128*j,128*(j+1))
                        val=expand([dev(np.frombuffer(raw,'u1'))],'t',c,self.shifts)
                        if j==0 and not np.array_equal(val.cpu().numpy(),decode([raw],'t',c)):raise ValueError('G0 decoding')
                        if role=='up':mat[p[rows]]=val
                        else:mat[rows,p]=val
                    if changed!=v['changed']:raise ValueError('wrong fit count')
                    if role=='down':
                        ix,words=unpage(bound_bytes(a.side/(n+'.top'),side[n]['top'],4096),n,BANK,4096*14336,'top')
                        mat.view(-1)[dev(ix.astype('i8'))]=dev((words.astype('u4')<<16).view('f4'))
                    w[arm]=mat
    return E


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','refit','parents'):p.add_argument(n,type=Path)
    p.add_argument('parent_pin');p.add_argument('phase',choices=('select','dev','gate','screen','compose','compose-dev','compose-gate'))
    p.add_argument('strength',choices=('both','half','full'));p.add_argument('--groups',nargs='+',choices=GROUPS,default=[])
    a=p.parse_args();a.refit_pin=PACKED;a.pin=CATALOG;a.ladder=True;a.isolate=False
    if ((a.phase=='select')!=(a.strength=='both') or a.phase.startswith('compose')!=bool(a.groups)
            or len(set(a.groups))!=len(a.groups) or len(a.groups)>4):raise ValueError('unexpected calibration/score arms')
    arms=('wide30','half','full') if a.strength=='both' else ('wide30',a.strength)
    if a.phase=='screen':arms=('wide30',*GROUPS)
    if a.phase.startswith('compose'):arms=('wide30','composed')
    pin={'select':SELECT,'dev':INPUT,'gate':GATE_INPUT,'screen':TRAIN,'compose':SELECT,'compose-dev':INPUT,'compose-gate':GATE_INPUT}[a.phase]
    with wsl.gpu_lock(GPU):run(a,variant(a,arms),arms,lambda d:d['format']=='B1-T1-ACT-1',input_pin=pin,input_rows=16 if pin in (TRAIN,SELECT) else 64)
