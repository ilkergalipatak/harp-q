"""Replay a sealed four-arm holdout from the actual vocabulary scores, no GPU required."""
import argparse
from pathlib import Path

import numpy as np

from audit_packet_clock import read
from budget_scope import save
from embedding_row_pilot import require
from freeze_mlp_holdout import CALIBRATION
from harpq.mistral_quality import token_losses
from harpq.repaired_envelope import PACKAGE
from mistral_tail import bound, compare_window, summarize, tensor
from score_llama_control import GGUF
from score_mlp_holdout import PANEL


def decision(base,candidate,old,new):
    require(all(x.shape==(64,) and np.isfinite(x).all() for x in (base,candidate))
            and all(0<=rest<=n<=4096 for n,rest in (old,new)),'missing windows or ranks')
    delta=candidate-base
    pairs=(delta[::2]+delta[1::2])/2
    sample=np.random.default_rng(20261126).choice(32,size=(10000,32),replace=True)
    interval=np.quantile(pairs[sample].mean(1),[.025,.975]).tolist()
    mean=float(delta.mean())
    checks=dict(loss=mean<=-.01,uncertainty=interval[1]<0,all_errors=new[0]<old[0],other_errors=new[1]<=old[1])
    return dict(mean=mean,interval=interval,wins=int((delta<0).sum()),checks=checks,**{'pass':all(checks.values())})


def audit(root,report_sha):
    src=root/'scores';rep=read(bound(src/'summary.json',report_sha))
    p=read(bound(root/'inputs/protocol.json',PANEL))
    ids=np.load(bound(root/'inputs/ids.npy',p['files']['ids']),allow_pickle=False)
    keys={'original','standard','down','q4_k_m'}
    require(ids.shape==(64,65) and set(rep['arms'])==keys and rep['panel']==PANEL and
            rep['package']==PACKAGE and rep['calibration']==CALIBRATION and len(rep['q4_reports'])==2
            and rep['changes']=={'down':[[-48,-960,-327680]]*32,'up':[[0,0,0]]*32},'different experiment')
    dense={k:tensor(src/(k+'.npy'),rep['files'][k],64) for k in keys-{'q4_k_m'}}
    a,b=dense['standard'][:,:8],dense['down'][:,:8]
    require(np.allclose(a,b,atol=.002,rtol=.002) and np.array_equal(a.argmax(2),b.argmax(2))
            and float(np.max(np.abs(a-b)))==rep['shared_error'],'different W4 prefix')
    hits={};loss={k:[] for k in keys};detail={k:[] for k in keys}
    for j,h in enumerate(rep['q4_reports']):
        sl=slice(j*32,j*32+32);d=src/f'q4-{j}';r=read(bound(d/'report.json',h))
        hids=p['files'][f'half{j}']
        require(np.array_equal(np.load(bound(root/'inputs'/f'half{j}.npy',hids),allow_pickle=False),ids[sl])
                and r['mode']=='q4_k_m' and r['ids']==hids and r['gguf']==GGUF and
                r['exe']=='e21a6a6f35624a85a7734f4976e0a2beb774262a113ffad292b6c43e7d789c2c' and
                'offloaded 33/33 layers to GPU' in bound(d/'stderr',r['stderr']).read_text(),'wrong control')
        arrays={k:v[sl] for k,v in dense.items()}
        arrays['q4_k_m']=tensor(d/'logits.f32',r['logits'],32,raw=True)
        for k,v in arrays.items():
            losses=token_losses(v,ids[sl,1:]).mean(1).tolist();loss[k].extend(losses)
            if k=='q4_k_m':require(np.allclose(losses,r['windows'],rtol=0,atol=1e-12),'wrong GGUF labels')
            detail[k].extend(compare_window(t,x,y) for t,x,y in zip(arrays['original'],v,ids[sl,1:],strict=True))
    arms={}
    for k in sorted(keys):
        w=np.asarray(loss[k]);s=summarize(detail[k]);row=rep['arms'][k]
        n=s['tail'];other=n-s['tail_tokens'].get(21984,0)
        require(np.allclose(w,row['windows'],rtol=0,atol=1e-12) and abs(w.mean()-row['nll'])<1e-12
                and abs(np.exp(w.mean())-row['ppl'])<1e-10 and (n,other,s['matches'],s['sentinel'])==
                (row['tail'],row['non_sentinel_tail'],row['matches'],row['sentinel']),'summary/score mismatch')
        hits[k]={(i,r[0]) for i,d in enumerate(detail[k]) for r in d['tail']}
        arms[k]=dict(correct=s['correct'],matches=s['matches'],nll=float(w.mean()),ppl=float(np.exp(w.mean())),
                     tail=n,non_sentinel_tail=other,sentinel=s['sentinel'])
    tails=lambda k:(arms[k]['tail'],arms[k]['non_sentinel_tail'])
    gate=decision(np.array(loss['standard']),np.array(loss['down']),tails('standard'),tails('down'))
    g=rep['gate']
    require(gate['pass']==g['pass'] and gate['wins']==g['wins'] and abs(gate['mean']-g['mean'])<1e-12
            and np.allclose(gate['interval'],g['interval'],atol=1e-12,rtol=0),'decision mismatch')
    old,new=hits['standard'],hits['down']
    return dict(source=report_sha,panel=PANEL,arms=arms,gate=gate,
                severe_overlap=dict(removed=len(old-new),introduced=len(new-old),both=len(old&new)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path);cli.add_argument('report_sha');cli.add_argument('out',type=Path)
    args=cli.parse_args();save(args.out,audit(args.root,args.report_sha))
