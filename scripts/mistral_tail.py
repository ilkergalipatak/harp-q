"""Count off-teacher argmaxes on closed, hash-bound Mistral corpus scores, one window at a time."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from audit_packet_clock import read
from budget_scope import save
from embedding_row_pilot import require
from harpq.integrity import sha256_file
from harpq.repaired_envelope import FAMILY, PACKAGE, UPPER_IDS
from harpq.upper_holdout import UPPER_PROTOCOL

ENVELOPE='dd4fd5aca5120e9576c1c07c13423e0ccae1c01d2a613e0777eeb05175c1cf9e'
SENTINEL=21984


def compare_window(teacher,scores,labels,*,sentinel=SENTINEL,cutoff=1000):
    require(teacher.ndim==2 and teacher.shape==scores.shape and len(teacher)>0
            and scores.dtype==teacher.dtype==np.float32 and labels.shape==(len(teacher),)
            and labels.dtype.kind in 'iu' and np.isfinite(teacher).all() and np.isfinite(scores).all(),
            'incomplete scores or labels')
    n,v=teacher.shape
    require(0<=sentinel<v and 1<cutoff<=v and int(labels.min())>=0 and int(labels.max())<v,
            'invalid rank or token')
    winner=scores.argmax(1);gold=teacher.argmax(1)
    rank=1+(teacher>teacher[np.arange(n),winner,None]).sum(1)
    return dict(positions=n,matches=int((winner==gold).sum()),correct=int((winner==labels).sum()),
                teacher_correct=int((gold==labels).sum()),teacher_sentinel=int((gold==sentinel).sum()),
                target_sentinel=int((labels==sentinel).sum()),max_rank=int(rank.max()),
                sentinel=[[int(i),int(rank[i])] for i in np.flatnonzero(winner==sentinel)],
                tail=[[int(i),int(winner[i]),int(rank[i]),int(labels[i]),int(gold[i])]
                      for i in np.flatnonzero(rank>=cutoff)])


def summarize(windows):
    require(bool(windows),'no windows')
    counts={k:sum(w[k] for w in windows) for k in
            ('positions','matches','correct','teacher_correct','teacher_sentinel','target_sentinel')}
    tail=[row for w in windows for row in w['tail']]
    return dict(**counts,tail=len(tail),tail_windows=sum(bool(w['tail']) for w in windows),
                tail_true_target=sum(p==label for _,p,_,label,_ in tail),
                rank_10000=sum(r>=10000 for _,_,r,_,_ in tail),max_rank=max(w['max_rank'] for w in windows),
                sentinel=sum(len(w['sentinel']) for w in windows),sentinel_windows=sum(bool(w['sentinel']) for w in windows),
                tail_tokens=dict(Counter(p for _,p,_,_,_ in tail)))


def bound(p,h):
    require(sha256_file(p)==h,'changed source: '+str(p))
    return p


def tensor(p,h,n,*,raw=False):
    shape=(n,64,32000)
    bound(p,h)
    if raw:
        require(p.stat().st_size==n*64*32000*4,'wrong raw GGUF logit size')
        return np.memmap(p,dtype='<f4',mode='r',shape=shape)
    x=np.load(p,allow_pickle=False,mmap_mode='r')
    require(x.shape==shape and x.dtype==np.float32,'wrong logit array')
    return x


def corpus(root):
    from audit_repaired_envelope import UPPER_AUDIT
    prior=read(bound(root/'audit.json',UPPER_AUDIT));protocol=read(bound(root/'inputs/protocol.json',UPPER_PROTOCOL))
    env=read(bound(root/'envelope.json',ENVELOPE))['quality']
    require(prior['family']==FAMILY and env['upper']==UPPER_AUDIT and protocol['ids']==UPPER_IDS
            and prior['protocol']==UPPER_PROTOCOL,'different weights or data')
    ids=np.load(bound(root/'inputs/ids.npy',UPPER_IDS),allow_pickle=False)
    require(ids.shape==(64,65) and ids.dtype==np.int64,'wrong corpus input')
    rep=read(bound(root/'repaired/report.json',prior['reports']['repaired']))
    hist=read(bound(root/'history/report.json',env['mixed']))
    require(hist['package']==PACKAGE and hist['ids']==rep['ids']==UPPER_IDS and rep['family']==FAMILY
            and hist['reports']['4']['spans']==[[0,8,2],[8,64,3]],'wrong precision history')
    whole={f'W{2*k}':tensor(root/'repaired'/f'p{k}-logits.npy',rep['data'][str(k)]['logits'],64)
           for k in (2,3,4)}
    whole['W4_then_W6']=tensor(root/'history/host4.npy',hist['reports']['4']['logits'],64)
    windows={k:[] for k in (*whole,'q4_k_m','q6_k')}
    for j,half_sha in enumerate(protocol['halves']):
        offset=32*j
        half=np.load(bound(root/'inputs'/f'half{j}.npy',half_sha),allow_pickle=False)
        require(np.array_equal(half,ids[offset:offset+32]),'changed target order')
        controls={}
        for kind in ('original','q4_k_m','q6_k'):
            folder=kind+str(j);d=root/folder;r=read(bound(d/'report.json',prior['reports'][folder]))
            require(r['ids']==half_sha and r['mode']==kind,'wrong teacher or GGUF rows')
            raw=kind!='original'
            controls[kind]=tensor(d/('logits.f32' if raw else 'logits.npy'),r['logits'],32,raw=raw)
        teacher=controls.pop('original')
        for k,x in {**{k:x[offset:offset+32] for k,x in whole.items()},**controls}.items():
            for y,t,labels in zip(x,teacher,half[:,1:],strict=True):
                windows[k].append(compare_window(t,y,labels))
    require(all(len(v)==64 for v in windows.values()),'incomplete corpus')
    return dict(parent=UPPER_AUDIT,envelope=ENVELOPE,ids=UPPER_IDS,sentinel=SENTINEL,cutoff=1000,
                totals={k:summarize(v) for k,v in windows.items()},windows=windows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();save(a.out,corpus(a.root))
