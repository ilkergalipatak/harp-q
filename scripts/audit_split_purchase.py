"""Independent CPU replay of matched histories, per-role masks, budgets and promotion tests."""
import argparse,json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL,REPL_SEAL
from audit_ffn_floor import MANIFEST,load,read,scope
from audit_live_funded import check
from audit_w2_first import evaluate
from harpq.channel_bands import LEAF
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import MAPS
from harpq.mistral_mixed import TRAIN_SHA
from harpq.qconfirm import check_placement
from harpq.split_purchase import ARMS,CONTROL,DIAG,INPUT_C,SEAL_C,choose,spans
from harpq.v4_prefix import BOOK
from harpq.w4_activation import CATALOG,distinct_windows
from score_llama_control import GGUF


def rank_masks(ru,rd,q):
    for v in (ru,rd):
        check(v.dtype==np.uint8 and np.array_equal(np.sort(v),np.arange(112)),'incomplete group permutation')
    a=np.zeros(112,bool);a[ru[:q[0]]]=True;d=np.zeros(112,'u1')
    for k in q[1:]:d[rd[:k]]+=1
    return a,d


def audit(d,prior,confirm=False,physical=False):
    stored=read(prior/'v4/result.json','52d0a98d2aa83bf50537b14d8e7a3d0d8d1182032c2a88438190fa3cccbf6558');scope(stored)
    def panel(p,pin):
        z=read(p/'seal.json',pin);ids=np.load(BytesIO(bound_bytes(p/'targets.npy',z['targets'],65536)),allow_pickle=False)
        check(z['source']==TRAIN_SHA and ids.shape==(64,65) and ids.dtype==np.dtype('<i8') and
              bound_bytes(p/'inputs.i64',z['inputs'],32768)==ids[:,:64].astype('<i8').tobytes(),'changed labels')
        return z,ids
    pa,ids=panel(prior/'panel',SEAL);seen={stored['scope']}
    def phase(p,arms,targets,pin):
        r=json.loads((p/'result.json').read_text());scope(r)
        check(r['scope'] not in seen and (r['vbank'],r['book'],r['maps'],r['fit'],r['manifest'],r['inputs'])==
              (VBANK,BOOK,MAPS,CATALOG,MANIFEST,pin) and set(r['pins'])==set(r['routes'])==set(arms) and
              r['reference_bytes']==stored['reference_bytes'] and r['position']==[0,16] and r['witness_arm']==arms[-1],'wrong graph')
        seen.add(r['scope']);wit=load(p/'witness.npz',r['witness'],8<<20);loss={};counts={}
        for k in arms:
            q,two=ARMS[k];t=r['routes'][k];check(set(t)==set(NAMES) and all(v==('diag' if n.endswith('gate_proj') else
                list(q) if n.endswith('up_proj') else 'split-'+k) for n,v in t.items()),'changed role tier')
            cnt=0
            for i in range(32):
                key=f'L{i:02d}_{k}_';ru,rd=(wit[key+kk] for kk in ('ru','rd'));a,z=rank_masks(ru,rd,q)
                check(two or np.array_equal(ru,rd),'energy order changed across roles')
                if i==0:
                    check(np.array_equal(ru,wit[f'L00_{CONTROL}_ru']) or two,'old cheap order changed')
                cnt+=int(np.sum((z>0)&~a))
                check(sum(l for off,l in spans(a,z))==sum(q)*LEAF,'bad extent bill')
            counts[k]=cnt;loss[k]=evaluate(p,k,r['pins'][k],targets)[0]
        return r,loss,counts
    r,loss,cnt=phase(d/'split-screen',tuple(ARMS),ids,CAL_INPUT)
    check(r['pins'][CONTROL]==stored['pins']['v4'],'control outputs did not reproduce byte-for-byte')
    base=loss[CONTROL];mean=lambda x:x[:,16:].mean(1)
    choice=choose(mean(base),{k:mean(x) for k,x in loss.items() if k not in DIAG and k!=CONTROL})
    summary=lambda x:float(np.exp(mean(x).mean()))
    out=dict(choice=choice,screen={k:dict(ppl=summary(x),vs_stock=contrast(x,base),optional=32*sum(ARMS[k][0])*LEAF,
                    down_only_groups_in_witness=cnt[k]) for k,x in loss.items()})
    avg={k:float(mean(x).mean()) for k,x in loss.items()}
    out['factorial_nll']=dict(up=avg['onlyup']-avg['neither'],down=avg['onlydown']-avg['neither'],
             interaction=avg[CONTROL]-avg['onlyup']-avg['onlydown']+avg['neither'])
    if not confirm:return out
    check(choice is not None,'confirmation not earned')
    pb,bi=panel(prior/'replica/panel',REPL_SEAL);pc,ci=panel(d/'panel',SEAL_C)
    check((pc['after'],pc['after_b'],pc['inputs'],pc['seed'],pc['excluded'])==(SEAL,REPL_SEAL,INPUT_C,620515,pb['excluded']+64)
          and len(pc['starts'])==64 and min(np.diff(pc['starts']))>=129 and
          min(abs(i-j) for i in pc['starts'] for j in pa['starts']+pb['starts'])>=129,'panel C overlaps prior')
    distinct_windows(ids,ci);distinct_windows(bi,ci)
    confirmed,v,c=phase(d/'split-confirm',(CONTROL,choice),ci,INPUT_C)
    p=d/'split-q4';ref=json.loads((p/'result.json').read_text());scope(ref)
    check(ref['scope'] not in seen and (ref['inputs'],ref['gguf'],ref['tool'],len(ref['parts']))==
          (INPUT_C,GGUF,'08d383e8edaf62ea6bdf18788f53301120a23b435e87443b74f632991df73fc3',2),'external identity')
    for j,(wire,_,log) in zip((0,32),ref['parts'],strict=True):
        check(sha256(' '.join(map(str,ci[j:j+32,:64].ravel())).encode()).hexdigest()==wire,'different external histories')
        check_placement({},33,bound_bytes(p/f'part{j}.stderr',log,1<<20).decode())
    q4=evaluate(p,'q4',ref['output'],ci)[0];a=contrast(v[choice],v[CONTROL]);e=contrast(v[choice],q4)
    out['confirmation']=dict(ppl={k:summary(x) for k,x in {**v,'q4':q4}.items()},vs_stock=a,vs_q4=e,
          stock_vs_q4=contrast(v[CONTROL],q4),internal=a['upper95_nll']<0 and max(a['half_ppl_pct'])<0 and a['relative_ppl_pct']<=-.5,
          external=e['upper95_pct']<=1,down_only_groups_in_witness=c[choice],windows=64,targets=3072)
    if physical:
        seen.add(ref['scope'])
        pr=phase_proof(d/'split-proof',confirmed,choice,seen)
        pin=sha256_file(d/'split-proof/result.json');wit=load(d/'split-proof/witness.npz',pr['witness'],8<<20)
        q=ARMS[choice][0];out['physical']={}
        for name in ('split-direct','split-faults'):
            z=json.loads((d/name/'result.json').read_text());scope(z);fault=name=='split-faults'
            check(z['scope'] not in seen and (z['arm'],z['faults'],z['proof'],z['cold'])==
                  (choice,fault,pin,1077022720) and set(z['rows'])=={str(i) for i in range(32)},'invalid physical worker')
            seen.add(z['scope']);bill=ok=requests=0;errors=[];changed=0
            for i in range(32):
                o=z['rows'][str(i)];k=f'L{i:02d}_';ru=wit[k+choice+'_ru'];normal=wit[k+choice+'_rd']
                rd=wit[k+'fault_rd'] if fault and i==0 else normal
                check(o['ru']==ru.tolist() and o['rd']==rd.tolist(),'physical selection differs')
                a1,d1=rank_masks(ru,rd,q);_,dn=rank_masks(ru,normal,q);changed+=int(np.sum(d1!=dn))
                plan=spans(a1,d1);expected=[[off,length,length,not(fault and (i==0 if off//LEAF%4==0 else i==17))]
                                             for off,length in plan]
                check(o['calls']==expected and len(o['errors'])==2 and all(0<=x<2e-5 for x in o['errors']),'physical billing or value')
                bill+=sum(x[2] for x in expected);ok+=sum(x[3] for x in expected);requests+=len(expected);errors+=o['errors']
            out['physical'][name]=dict(optional_bytes=bill,cold_bytes=z['cold'],calls=requests,admitted=ok,
                  max_rel_l2=max(errors),changed_down_group_depths_after_fault=changed)
    return out


def phase_proof(p,confirmed,choice,seen):
    r=json.loads((p/'result.json').read_text());scope(r)
    check(r['scope'] not in seen and (r['witness_arm'],r['position'])==(choice,[0,16]) and
          r['pins']=={choice:confirmed['pins'][choice]} and r['routes']=={choice:confirmed['routes'][choice]} and
          all(r[k]==confirmed[k] for k in ('inputs','vbank','book','fit','manifest','maps','reference_bytes')),
          'physical proof oracle changed the model')
    # Actually re-open this isolated worker's compact outputs as well.
    check(sha256_file(p/(choice+'.npz'))==r['pins'][choice],'wrong single-arm logits')
    seen.add(r['scope']);return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','prior'):p.add_argument(n,type=Path)
    p.add_argument('--confirm',action='store_true');p.add_argument('--physical',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    raw=json.dumps(audit(a.root,a.prior,a.confirm or a.physical,a.physical),sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
