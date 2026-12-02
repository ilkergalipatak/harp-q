"""Verify disjoint fit, paid packet identities, independent projection math and language gates."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_ffn_floor import read,load,scope
from audit_live_funded import check
from audit_split_purchase import rank_masks
from audit_trellis_cal import Q4
from audit_upstream_cross import PREVIOUS
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.block_codec_fit import INPUT
from harpq.conditional_up import VBANK,CAL_INPUT
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.mistral_spec import SHARDS
from harpq.paired_correction import SIZE,optional
from harpq.refinement_regret import decision
from harpq.split_purchase import spans
from harpq.w4_activation import FIT
from prepare_codec_fit import histories


def audit(d,old,qdir,fit,panel,missing=False):
    prev=read(old/'transfer-screen/result.json',PREVIOUS);q4=read(qdir/'regret-q4/result.json',Q4)
    scope(prev);scope(q4);seen={prev['scope'],q4['scope']}
    fp=d/'correction-fit';catpin=sha256_file(fp/'catalog.json');cat=read(fp/'catalog.json',catpin)
    check(cat['format']=='HQCOR001' and cat['parent']==VBANK and cat['inputs']==INPUT and
          set(cat['layers'])=={str(i) for i in range(32)} and histories(fit,panel)==(d/'block-fit-inputs.i64').read_bytes(),'wrong fit')
    ids=array(panel/'targets.npy',read(panel/'seal.json',SEAL)['targets'])
    full={};bills={};verify=[]
    for phase in (['fit','screen','missing'] if missing else ['fit','screen']):
        p=d/('correction-'+phase);r=json.loads((p/'result.json').read_text());scope(r)
        train=phase=='fit';absent=phase=='missing';arms=['funded'] if train else ['base','funded','corrected']
        check(r['scope'] not in seen and all(r[k]==prev[k] for k in ('manifest','reference_bytes','book','maps','vbank','fit','position'))
              and (r['inputs'],r['catalog'],r['original_shards'])==(INPUT if train else CAL_INPUT,None if train else catpin,
                 {k:h for k,(_,h) in SHARDS.items()} if train else {}) and set(r['pins'])==set(r['routes'])==set(arms)
              and r['correction']=='paired-ridge8-v1','unexpected worker')
        seen.add(r['scope']);w=load(p/'witness.npz',r['witness'],12<<20)
        for arm in arms:
            tr=r['routes'][arm];q=(20,60,12 if arm=='base' else 11,0)
            check(set(tr)==set(NAMES) and all(t==('diag' if n.endswith('gate_proj') else list(q) if n.endswith('up_proj')
                         else 'split-'+arm) for n,t in tr.items()),'bad route')
            amount=requests=0
            for i in range(32):
                j=str(i);tag=f'L{i:02d}';key=tag+'_'+arm+'_';row=cat['layers'][j]
                e=spans(*rank_masks(w[key+'ru'],w[key+'rd'],q));amount+=sum(n for _,n in e);requests+=len(e)
                if train:
                    check(r['records'][j]==row and row['size']==SIZE and 0<row['captured']<=1 and
                          np.isfinite(row['fit_ratio']) and row['fit_ratio']>=0 and row['orth_error']<1e-7 and row['ridge']>0,
                          'invalid fit factors/metrics')
                elif arm=='corrected':
                    if absent:
                        check(r['records'][j]==dict(sha=row['sha'],size=0),'fallback did not skip record');continue
                    check(r['records'][j]==dict(sha=row['sha'],size=SIZE),'wrong acquired record')
                    parts=optional(fp/(tag+'.hqc'),i,VBANK,row['sha']);check(parts is not None,'bad record')
                    b,v=[t.astype('f8') for t in parts]
                    x,y,o=[w[tag+'_'+t].astype('f8') for t in ('cx','cy','co')]
                    check(all(t.shape==(4096,) and np.isfinite(t).all() for t in (x,y,o)),'bad projection witness')
                    pred=(x@b)@v.T;err=float(np.linalg.norm((o-y)-pred)/max(np.linalg.norm(pred),1e-14))
                    check(err<.001,'independent correction mismatch');verify.append(err);amount+=SIZE;requests+=1
            if phase=='screen':bills[arm]=dict(bytes=amount,requests=requests)
            value=evaluate(p,arm,r['pins'][arm],array(fit,FIT) if train else ids,rows=32 if train else 64)[0]
            if phase=='screen':full[arm]=value
        if not train:check(r['pins']['base']==prev['pins']['base'],'baseline did not reproduce')
        if absent:check(r['pins']['corrected']==r['pins']['funded'] and np.array_equal(value,full['funded']),'fallback changes logits')
    full['q4']=evaluate(qdir/'regret-q4','q4',q4['output'],ids)[0]
    check(q4['inputs']==CAL_INPUT and bills['corrected']['bytes']==421789696 and bills['corrected']['requests']==2592,'wrong comparison/bill')
    c={k:contrast(full['corrected'],full[k]) for k in ('base','funded','q4')}
    return dict(catalog=catpin,ppl={k:float(np.exp(x[:,16:].mean())) for k,x in full.items()},comparisons=c,
                funded_vs_base=contrast(full['funded'],full['base']),internal=decision(c['base']),external=c['q4']['upper95_pct']<=1,
                max_factor_rel_l2=max(verify),bills=bills,missing_verified=missing,windows=64,targets=3072)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','prior','qdir','fit','panel'):p.add_argument(k,type=Path)
    p.add_argument('--missing',action='store_true');a=p.parse_args()
    print(json.dumps(audit(a.root,a.prior,a.qdir,a.fit,a.panel,a.missing),indent=2,sort_keys=True,allow_nan=False))
