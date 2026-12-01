"""Secondary analysis with the original qualification, not a timer-derived classification."""
import argparse,json
from pathlib import Path

from audit_marian_bands import read,require
from audit_marian_clock import DOCS,ledger,parts
from audit_marian_policy_clock import EVIDENCE
from audit_marian_unpack_clock import verified_period
from harpq.integrity import sha256_file
from harpq.marian_unpack_tiers import groups,summarize


def report(wmt,d,pin):
    primary=read(d/'result.json',pin)
    require(primary['scopes']==12 and sha256_file(d/'receipts.sha256')==primary['ledger'],'incomplete primary')
    pins=ledger(d/'receipts.sha256');arm='teacher-stream'
    docs=read(wmt/'free-v1/score-v1/witness.json',DOCS)['docs']
    src=wmt/'cache-v1/wide'/arm
    ref=read(src/'manifest.json',ledger(EVIDENCE/'marian-cache.sha256')[f'wide/{arm}/manifest.json'])
    bins=[groups(bytes.fromhex(row['sources'])) for row in parts(src,ref)]
    def times(cell):
        result=[]
        for i in (0,3):
            _,clock,_=verified_period(wmt,d,arm,cell,i,pins[f'{cell}/{arm}/p{i}/manifest.json'],primary['operator'])
            result.append([c[2] for c in clock])
        return result
    result=summarize(docs,bins,times('eager'),times('fused'))
    p=primary['effects'][arm+'/fused-vs-eager']
    n=2*result['positions'];require(n==p['control']['samples']==p['candidate']['samples'],'lost positions')
    for key,label in [('eager_total_ns','control'),('fused_total_ns','candidate')]:
        require(abs(result[key]/n/1e6-p[label]['mean_ms'])<1e-12,'does not reconcile to full clock')
    return dict(primary_sha=pin,**result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('wmt',type=Path);p.add_argument('out',type=Path)
    p.add_argument('primary');a=p.parse_args();print(json.dumps(report(a.wmt,a.out,a.primary),sort_keys=True,allow_nan=False))
