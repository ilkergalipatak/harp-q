"""Read only the four sealed teacher clocks; canonical position pairs in both orders."""
import argparse,json
from pathlib import Path
from audit_marian_clock import DOCS,ledger,parts,read,require,unique_periods
from audit_marian_policy_clock import EVIDENCE,QUALIFIED,period
from harpq.integrity import sha256_file
from harpq.marian_band_cache import CAPS,sources
from harpq.marian_hit_cost import summarize
from harpq.marian_cache_clock import policy_schedule


def report(study):
    d=study/'policy-clock-v1';pins=ledger(EVIDENCE/'marian-policy-clock.sha256')
    require(sha256_file(d/'receipts.sha256')==pins['receipts.sha256'],'changed clock ledger')
    docs=read(study/'free-v1/score-v1/witness.json',DOCS)['docs']
    scopes=[];rounds={'wide':[],'folded':[]};arm='teacher-stream';ids=None;records=None
    for cell,(prior,seal) in QUALIFIED.items():
        rel=f'{cell}/{arm}/manifest.json';p=study/prior/rel
        rows=list(parts(p.parent,read(p,ledger(EVIDENCE/seal)[rel])))
        order=[(r['id'],len(r['ids'])) for r in rows]
        require(len(order)==len(docs)==256 and len(set(i for i,_ in order))==256
                and (ids is None or order==ids),'mismatched teacher sentences or targets')
        ids=order
        if cell=='wide':
            records=[bytes.fromhex(r['sources']) for r in rows]
            require(all(v==sources(bytes.fromhex(r['bands']),*CAPS['wide'])
                        for r,v in zip(rows,records,strict=True)),'physical source replay mismatch')
    for i in range(4):
        key=f'{arm}/p{i}/manifest.json';s,c,_=period(study,d,arm,i,pins[key])
        scopes.append(s);rounds[policy_schedule(i)[0]].append([row[2] for row in c])
    unique_periods(scopes);require(len(set(docs))==170,'wrong document witness')
    cells=summarize((doc,records[j],*[ [v[j] for v in rounds[arm]] for arm in ('wide','folded') ])
                    for j,doc in enumerate(docs))
    require(sum(v['calls'] for v in cells.values())==17959,'missing continuation')
    return dict(clock_ledger=pins['receipts.sha256'],scopes=len(scopes),distinct_calls=17959,
                docs=170,rounds=2,cells=cells,causal=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);a=p.parse_args()
    print(json.dumps(report(a.study),allow_nan=False,sort_keys=True))
