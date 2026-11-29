"""Audit fresh memory receipts against every archived common-history full-K score."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_k_tail import bounded,npfile,need,MANIFEST,CERT,GPU,verify_admission,sha256_file,MAPPING
from harpq.anchor_decode_check import check_scores

OLD='794634e1e8e6f1737f0e53b6367476f285a9342ec262f9cf348ff40686d5eabe'
CAL='65a0cce941bad73970f0064a783f4d0de787d42fcf3c025faf6a844c8ddbf023'


def audit(a):
    prior=bounded(a.prior/'common.json',OLD);m=bounded(a.manifest,MANIFEST)['index']
    refs=[npfile(a.prior/f'common-{i}.npy',rec['raw']) for i,rec in enumerate(prior['steps'])]
    def ledger(n):
        v=m[n];r,c=v['shape'];w=[80,64] if v['kind']=='Q4_K' else [82,64,64]
        expected=[r*c//256*s for s in w]
        need(v['size']==[4096+((s+4095)//4096)*4096 for s in expected],'wrong size')
        return [n,len(w),sum(v['size']),sum(expected)]
    aux=[ledger(n) for n in ('token_embd.weight','output.weight')]
    body=[ledger(f'blk.{i}.{role}.weight') for i in range(32) for role in MAPPING]
    summary={};arr={};input_ids=prior['last_inputs']
    for arm in ('dense','packed'):
        p=a.root/('aux-'+arm);r=json.loads((p/'run.json').read_bytes())
        verify_admission(GPU,r['idle']);need([r[k] for k in ('mode','seal','cert','gpu','cal')]==
              [arm,MANIFEST,CERT,GPU,CAL] and r['aux']==aux==prior['aux'],'wrong identity')
        storage=([32000*4096*4]*2 if arm=='dense' else [b[3] for b in aux])
        need(r['storage']==storage and r['rows']==([] if arm=='dense' else [[19,16],[128000,128]]),'not a bounded row consumer')
        arr[arm]=npfile(p/'scores.npy',r['scores']);scores=arr[arm]
        need(scores.shape==(4,32000) and len(r['steps'])==4,'incomplete real request')
        for i,s in enumerate(r['steps']):
            need(s['traffic']==body and [s['input'],s['count'],s['token'],s['kv']]==
                 [input_ids[i],16 if i==0 else 1,prior['tokens'][i],prior['steps'][i]['kv']],'trajectory or traffic')
            need(int(scores[i].argmax())==s['token'],'unbound score')
        results=[check_scores(scores,np.stack([r[i] for r in refs])) for i in (0,1)]
        readings=[r['start'],r['ready'],*(s['memory'] for s in r['steps']),r['final']]
        need(all(len(q)==4 and 0<=q[0]<=q[1]<=q[3] and q[0]<=q[2]<=q[3] for q in readings)
             and all(hi[1]>=lo[1] and hi[3]>=lo[3] for lo,hi in zip(readings,readings[1:])),'inconsistent allocator')
        summary[arm]=dict(ready=r['ready'][0]-r['start'][0],peak=r['final'][1]-r['start'][0],
                          reserved_peak=r['final'][3],storage=sum(storage),results=results,raw=sha256_file(p/'run.json'))
    pair=check_scores(arr['packed'],arr['dense'])
    freed={k:summary['dense'][k]-summary['packed'][k] for k in ('ready','peak','storage')}
    # Hypothetical unchanged compressed projection pools in the 4-GiB direct-reader design.
    cap=(512+2304)*2**20;required=sum(b[3] for b in body)
    return dict(arms=summary,freed=freed,tokens=prior['tokens'],pair=pair,prior=OLD,
                passed=min(freed['ready'],freed['peak'])>=768*2**20,
                floor4_before=required-cap,floor4_if_reassigned=max(0,required-cap-freed['storage']),
                total_client_cap_verified=False,timing=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('root','prior','manifest'):p.add_argument(n,type=Path)
    print(json.dumps(audit(p.parse_args()),sort_keys=True,allow_nan=False))
