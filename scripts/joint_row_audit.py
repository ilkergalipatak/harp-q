"""Audit actual Mistral row and native packet reads from the four predeclared workers."""
import argparse
import json
from pathlib import Path

from embedding_row_pilot import DENSE,IDS,LIB,dense_prefix,require,save
from harpq.embedding_rows import MISTRAL_INDEX
from harpq.integrity import sha256_file
from harpq.repaired_envelope import PACKAGE,UPPER_IDS


def check_step(step,direct,cap,phase):
    ids=step['ids'];s=step['ledger'];physical=step['counts']['ssd_physical']
    # Independent page-set derivation for this *specific sealed* 32000x4096 table.
    pages={p for i in ids for p in range((104+16384*i)//4096,(103+16384*(i+1))//4096+1)} if direct else set()
    quoted=len(pages)*4096
    returned=sum(min(4096,104+32000*16384-p*4096) for p in pages)
    packet=s['quotes'];cost=[q+quoted for q in packet]
    require(len(packet)==4 and all(type(n) is int and n>=0 and n%4096==0 for n in packet)
            and s['prefix']==max((p for p in (2,3) if cost[p-1]<=cap),default=0)!=0,'wrong admission')
    require((s['charged'],s['completed'],physical)==(packet[s['prefix']-1],)*3 and
            s['fallback_projections']==step['counts'].get('fallback_projections',0)==0 and
            (s['phase'],s['columns'],s['members'])==(phase,len(ids),[0]),'wrong full forward')
    require(step['row_bytes']==(16384*len(set(ids)) if direct else 0),'wrong useful rows')
    if direct:
        require(s['combined_quotes']==cost and s['combined_charged']==physical+quoted and
                s['row_io']==dict(quoted=quoted,charged=quoted,returned=returned),'wrong joint ledger')
    else:require(not any(k in s for k in ('row_io','combined_quotes','combined_charged')),'unexpected row read')
    return physical+quoted


def compare_dense(native,gold,tokens):
    import numpy as np
    require(native.shape==gold.shape==(19,32000) and native.dtype==gold.dtype=='float32' and
            np.isfinite(gold).all() and np.isfinite(native).all() and np.allclose(native,gold,atol=.002,rtol=.002)
            and np.array_equal(native.argmax(-1),gold.argmax(-1)) and gold[15:].argmax(-1).tolist()==tokens,
            'independent dense scores mismatch')
    return float(abs(native-gold).max())


def audit(out):
    import numpy as np
    require(sha256_file(IDS)==UPPER_IDS and sha256_file(DENSE)==
            '762f20cb65fa3a148cd27957ded6df14d3f6d391413cfad039c06bfaea3cd32c','wrong sources')
    prompt=np.load(IDS,allow_pickle=False)[31,:16].tolist()
    w4=dense_prefix(np.load(DENSE,allow_pickle=False))
    groups=set();result={}
    for gib in (2,4):
        base=None;case={}
        for lane,gpu in [('resident',256),('reinvest',704)]:
            d=out/f'h{gib}-{lane}';r=json.loads((d/'run.json').read_bytes());direct=lane=='reinvest'
            require(r['scores']==sha256_file(d/'scores.npy') and r['receipt']==PACKAGE and r['lib']==sha256_file(LIB)
                    and r['lane']==lane and r['host_gib']==gib and r['aligned_cap']==4<<30 and r['eligible']==[2,3]
                    and r['cache_mib']==[gpu,256 if gib==2 else 1280] and r['probe']==[0,2,0]
                    and 0<r['peak']<=gib<<30 and not r['oom'] and r['group'] not in groups
                    and r['pages']>0 and r['index_pages']>0,'invalid worker or envelope')
            groups.add(r['group'])
            require(r['row_index']==(MISTRAL_INDEX if direct else None)
                    and r['embedding_resident']==(0 if direct else 524288000)
                    and r['embedding_h2d']==(19*16384 if direct else 524288000),'wrong placement')
            scores=np.load(d/'scores.npy',allow_pickle=False);tokens=r['token_ids']
            require(scores.shape==(19,32000) and scores.dtype=='float32' and np.isfinite(scores).all()
                    and scores[15:].argmax(-1).tolist()==tokens and 2 not in tokens[:-1],'invalid logits')
            if base is not None:require(np.array_equal(base,scores),'placement changed scores')
            base=scores
            steps=r['steps'];expected=[prompt[:8],prompt[8:],*[[i] for i in tokens[:-1]]]
            require([s['ids'] for s in steps]==expected and [s['active_kv'] for s in steps]==
                    [p*262144 for p in (8,16,17,18,19)],'wrong history or active KV')
            prefixes=[s['ledger']['prefix'] for s in steps]
            require(prefixes==([2]*5 if gib==2 else [2,3,3,3,3]),'unexpected precision trajectory')
            charged=[check_step(s,direct,4<<30,'prompt' if i<2 else 'decode') for i,s in enumerate(steps)]
            case[lane]=dict(charged=charged,h2d=[s['counts']['weight_h2d'] for s in steps],tokens=tokens,
                    prefixes=prefixes,peak=r['peak'],torch_peak=r['torch_peak'],scores=r['scores'],
                    report=sha256_file(d/'run.json'),row_bytes=[s['row_bytes'] for s in steps])
        if gib==2:
            case['dense_max_abs']=compare_dense(base,w4,tokens)
        result[str(gib)]=case
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    a=p.parse_args();save(a.out/'audit.json',audit(a.out));print(sha256_file(a.out/'audit.json'))
