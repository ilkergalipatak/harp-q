"""Compare authenticated opening policies to the previously audited stage-source block."""
import argparse
from collections import Counter
import json
from pathlib import Path
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.moe_demand import GROUPS,group_options
from harpq.moe_open_trace import audit_reads
from check_routed_experts import require


def read(p):return json.loads(p.read_bytes())


def audit(a):
    d=a.root/'package';receipt=json.loads(bound_bytes(d/'receipt.json',a.receipt_sha,65536))
    group_options(d,a.receipt_sha,'demand',a.pin)
    experts=json.loads(bound_bytes(d/'experts/expert-set.json',receipt['catalog'],65536))
    manifests=[receipt['attention'],*(x['manifest_sha256'] for x in experts['experts'])]
    sizes={};tables={}
    for g,h in zip(GROUPS,manifests,strict=True):
        manifest=json.loads(bound_bytes(d/g/'manifest.json',h,65536))
        sizes[g]={p['name']:p['size'] for p in manifest['packs']}
        tables[g]=44+32*manifest['packet_count']
    ref=a.reference/'stream';gold=read(ref/'report.json')
    require(gold['mode']=='stream' and gold['receipt']==a.receipt_sha and gold['kind']==receipt['kind'],
            'wrong prior stage-source run')
    report={};actual={}
    for mode in ('extent','demand'):
        folder=a.root/mode;r=read(folder/'report.json');opens=dict.fromkeys(GROUPS,0);traffic=Counter();rows={}
        require(r['mode']=='stream' and r['kind']==gold['kind'] and r['receipt']==a.receipt_sha and
                r['device']==gold['device']=='NVIDIA GeForce RTX 4090' and r['opening']==mode and
                r['library']==sha256_file(a.library) and r['demand_set']==(a.pin if mode=='demand' else None)
                and set(r['data'])==set(gold['data'])==set('1234'),'wrong arm, source or hardware')
        for p,v in r['data'].items():
            old=gold['data'][p];hashes=v['hashes']
            require(hashes==old['hashes'] and set(hashes)=={'hidden','key','value','router','top2'},'block output differs')
            for k,h in hashes.items():
                for base in (ref,folder):require(sha256_file(base/f'p{p}-{k}.npy')==h,'array checksum')
            require(len(v['steps'])==2,'missing decode')
            for s,t in zip(v['steps'],old['steps'],strict=True):
                require(s['routes']==t['routes'] and s['opens']==t['opens'],'wrong top-2 or expert opens')
                for c,b in zip(s['calls'],t['calls'],strict=True):
                    require({k:x for k,x in c.items() if k!='requests'}=={k:x for k,x in b.items() if k!='requests'}
                            and 0<c['requests']<=b['requests'],'wrong routed compute or packet traffic')
                    traffic.update({k:c[k] for k in ('ssd_physical','weight_h2d','requests')})
            opens['attention']+=1
            for g,n in zip(GROUPS[1:],v['steps'][-1]['opens'],strict=True):opens[g]+=n
            rows[p]=v['steps']
        with (a.root/f'{mode}.strace').open() as f:
            witness=audit_reads(f,root=d,sizes=sizes,opens=opens,tables=tables,mode=mode)
        report[mode]=dict(witness,**traffic);actual[mode]=rows
    require(actual['extent']==actual['demand'],'opening policy changed projection calls')
    return dict(kind=receipt['kind'],receipt=a.receipt_sha,demand_set=a.pin,library=sha256_file(a.library),
                matched_arrays=20,arms=report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','reference','library'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('pin','receipt-sha'):p.add_argument('--'+k,required=True)
    a=p.parse_args();result=audit(a)
    with (a.root/'audit.json').open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
    print(json.dumps(result,sort_keys=True),flush=True)
