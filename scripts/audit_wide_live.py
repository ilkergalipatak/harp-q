"""Reprice W6/30 live receipts and compare with the frozen language and no-KV oracles."""
import argparse,json
from hashlib import sha256
from pathlib import Path

import numpy as np
from audit_live_funded import check,check_scope
from harpq.channel_bands import LEAF
from harpq.funded_cost import paired_clock
from harpq.funded_live import compare_logits
from harpq.integrity import sha256_file
from harpq.wide_live import CAPACITY,layout,transfers

KERNEL='f4446ae331dc359ca7971343829c4e18bf76d39975a4e41d127c4e70dad51e63'
OLD_MANIFEST='38914a8c6875d611a28c58701e9e7f2a6ba3959255d27923508fd518ef81f3a5'


def receipt(p):return json.loads((p/'result.json').read_text())


def compare_route(actual,reference):
    transfers(actual,actual);transfers(reference,reference)
    return [int(a!=b) for a,b in ((set(actual),set(reference)),
                                   (set(actual[:2]),set(reference[:2])),(actual,reference))]


def run(root,prior,proof=False):
    seen=set();refs={};hist={};out={'rows':{},'cells':{},'strict_pass':True}
    oracle=receipt(root/'oracle');check_scope(oracle,seen)
    check(oracle['arm']=='wide30' and sha256_file(root/'oracle/reference.npz')==oracle['output'],'oracle identity')
    with np.load(root/'oracle/reference.npz',allow_pickle=False) as f:z,rank=f['logits'],f['routes']
    check(z.shape==(2,27,32000) and rank.shape==(2,27,32,30) and rank.dtype==np.uint8,'oracle shape')
    check(sha256_file(prior/'ladder/result.json')==OLD_MANIFEST,'development manifest')
    priorpin=receipt(prior/'ladder')['pins']['wide30'];pf=prior/'ladder/wide30.npz'
    check(sha256_file(pf)==priorpin,'development outputs')
    with np.load(pf,allow_pickle=False) as f:known,top,lz=f['known'],f['top'],f['lz']
    if proof:out['proof_pass']=True
    for row,cap in ((0,4),(32,2),(32,4),(0,2)):
        key=f'{row}-{cap}';p=root/('wide-'+key);v=receipt(p);check_scope(v,seen)
        y=np.load(p/'scores.npy',allow_pickle=False);sha=sha256_file(p/'scores.npy');idx=row//32
        check((v['row'],v['gib'],v['arm'],v['mode'],v['output'],v['kernel'])==
              (row,cap,'wide30','plain',sha,KERNEL),'worker identity')
        ts=v['tokens'];generated=v['generated'];res=compare_logits(y,z[idx],ts,generated)
        check(sha256(np.asarray(ts[:16],'<i8').tobytes()).hexdigest()==v['prompt'],'unsealed prompt')
        check(hist.setdefault(row,ts)==ts and refs.setdefault(row,sha)==sha,'cross-budget scores')
        check(0<v['reserved']<=v['cap']==1728<<20 and 0<v['host_peak']<=cap<<30 and
              v['embedding']==27*8192 and len(v['steps'])==len(v['routes'])==27,'resource envelope')
        dif=np.zeros(3,int);warm=v['steps'][16:];rd=[];h2d=[];strict_ns=[]
        depth={};hits=[]
        for pos,(trace,step) in enumerate(zip(v['routes'],v['steps'],strict=True)):
            check(len(trace)==32,'incomplete trace');hs=[]
            for i,t in enumerate(trace):
                ids=t['ids']
                check((t['layer'],t['read'],t['h2d'],t['slot_bytes'],t['faults'])==
                      (i,92*LEAF,CAPACITY,224,[]),'wrong route or cost')
                dif+=compare_route(ids,rank[idx,pos,i].tolist())
                hit=0
                for s,k in enumerate(ids):
                    _,_,h=layout(s);old=depth.get((i,k),0)
                    hit+=old>=h;depth[i,k]=max(old,h)
                hs.append(hit)
            hits.append(hs)
            b,h=step['parents']
            check(step['child']==[32*92*LEAF,32*CAPACITY,7168] and step['row']==8192
                  and step['proc_read']>=b+32*92*LEAF+8192 and step['ns']>0,'position accounting')
            if pos>=16:
                rd.append(step['proc_read']);h2d.append(h+32*CAPACITY+8192);strict_ns.append(step['ns'])
        # Old full-window scorer saw corpus continuations rather than generated
        # IDs: compare only causal positions common to both (no future targets).
        pre=y[:16].astype('f8');mx=pre.max(-1)
        nll=mx+np.log(np.exp(pre-mx[:,None]).sum(-1))
        delta=np.max(np.abs((nll[:15]-pre[np.arange(15),ts[1:16]])-(lz[row,:15]-known[row,:15])))
        check(np.array_equal(pre.argmax(-1),top[row,:16]) and delta<.03,'sealed corpus prefix disagreement')
        res.update(max_corpus_prefill_abs_nll=float(delta),changed_selected_and_deep_and_order=dif.tolist())
        out['rows'][str(row)]=res;out['strict_pass'] &= bool(res['pass'] and not dif[:2].any())
        cell=dict(warm_ms=(np.array([np.mean(strict_ns),np.quantile(strict_ns,.95)])/1e6).tolist(),
                  guest_range=[min(rd),max(rd)],h2d_range=[min(h2d),max(h2d)],
                  cuda_reserved=v['reserved'],host_peak=v['host_peak'])
        out['cells'][key]=cell
        if not proof:continue
        pp=root/'proof-study'/('proof-'+key);w=receipt(pp);check_scope(w,seen)
        check(w['mode']=='proof' and w['scope']!=v['scope'] and 0<w['host_peak']<=cap<<30 and
              0<w['reserved']<=w['cap'] and w['output']==sha256_file(pp/'scores.npy')==sha and all(w[k]==v[k]
              for k in ('row','gib','generated','tokens','cap','cache_bytes','embedding','staging','arm','kernel','cold','prompt')),
              'proof changed experiment')
        check(len(w['routes'])==len(w['steps'])==27,'proof horizon')
        for j,(trace,strict) in enumerate(zip(w['routes'],v['routes'],strict=True)):
            check(len(trace)==32,'missing proof layer')
            for i,(entry,old) in enumerate(zip(trace,strict,strict=True)):
                check({k:v for k,v in entry.items() if k!='proof_hits'}==old and
                      entry['proof_hits']==hits[j][i],'fault, wrong cached proof or changed route')
            t=w['steps'][j]
            check(all(t[k]==v['steps'][j][k] for k in ('parents','child','row'))
                  and t['proc_read']>=t['parents'][0]+t['child'][0]+t['row'] and
                  (j<16 or t['proc_read']==v['steps'][j]['proc_read']),'proof traffic')
        q=paired_clock(strict_ns,[t['ns'] for t in w['steps'][16:]])
        cell.update(proof=q,proof_warm_hit_fraction=float(np.mean(hits[16:])/30),
                    proof_host_peak=w['host_peak'],proof_reserved=w['reserved'])
        out['proof_pass'] &= q['passes']
    check(sha256(np.asarray([hist[i] for i in (0,32)],'<i8').tobytes()).hexdigest()==oracle['history'],'oracle histories')
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('prior',type=Path)
    p.add_argument('--proof',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    r=run(a.root,a.prior,a.proof);raw=json.dumps(r,indent=2,sort_keys=True,allow_nan=False)
    if a.out:
        with a.out.open('x') as fp:fp.write(raw+'\n')
    print(raw);raise SystemExit(0 if r['strict_pass'] else 1)
