"""Offline cross-check of six bounded native runs against a sealed no-cache full-logit oracle audit."""
import argparse
import json
from collections import Counter
from pathlib import Path

from audit_anchor_confirmation import GPU, MANIFEST, check_table
from audit_anchor_decode import QUALITY
from harpq.anchor_decode_check import resident_ledger
from harpq.anchor_residency import choose_slots
from harpq.anchor_shared import SHARED
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_spec import PROJECTIONS, PROMPT_IDS

NATIVE='d0a53c1331908f5c3ef828b4e012ff8d0db4055a31bf6f1140ed2c5def4e366d'
# Fixed without looking at GPU run output.
WARM={(0,0):[5475663872,5343543296],(512,0):[4922671104,4807000064],
      (512,384):[4508975104,4807000064],(512,2304):[2433875968,4807000064]}


def require(ok, msg):
    if not ok:raise ValueError(msg)


def audit(a):
    def sealed(path,digest):
        return json.loads(bound_bytes(path,digest,1<<20))
    gold=sealed(a.baseline,NATIVE);quality=sealed(a.quality,QUALITY)
    index=sealed(a.manifest,MANIFEST)['matrices'];digest=quality['tables']['chosen']
    t=bound_bytes(a.table,digest,224);plan=dict(zip(sorted(index),t,strict=True))
    cold=check_table(index,t,4,1)
    require(cold==WARM[0,0]==gold['bill']==quality['bill'],'model bill')
    order=[f'model.layers.{i}.{op}' for i in range(32) for op in PROJECTIONS]
    results={}
    for gib in (2,4):
        ref=gold['arms'][f'native-{gib}']
        for label,limits in [('none',(0,0)),('gpu',(512,0)),('both',(512,384 if gib==2 else 2304))]:
            root=a.root/f'{label}-{gib}';v=json.loads((root/'result.json').read_bytes())
            require((v['gpu'],v['manifest'],v['quality'],v['table'],v['library'],v['shared_manifest'],v['mode'])
                    ==(GPU,MANIFEST,QUALITY,digest,gold['kernel'],SHARED,'native'),'provenance')
            require(len(set(v['hidden_sources']))==2 and [v['shared'],v['shared_device']]==[524820480,1049640960]
                    and v['buffers']==ref['buffers'],'source isolation and staging')
            s,e=v['scope_start'],v['scope_end']
            require(s['name']==e['name'] and s['limit']==e['limit']==gib<<30 and
                    s['swap_limit']==e['swap_limit']==0 and s['peak']<=e['peak']<=e['limit'] and
                    all(e['events'][k]==0 for k in ('oom','oom_kill','max')),'RAM envelope')
            cache=v['residency'];slots=choose_slots(index,plan,*(x<<20 for x in limits))
            require(cache['slots']=={n:list(row) for n,row in slots.items()} and cache['limits_mib']==list(limits),
                    'allocation or limits changed')
            alloc=cache['allocated']
            require(alloc=={k:sum(size for tier,_,size in slots.values() if tier==k) for k in ('gpu','ram')}
                    and all(alloc[k]<=x<<20 for k,x in zip(('gpu','ram'),limits,strict=True)),'pool geometry')
            hist=list(PROMPT_IDS);measured=[];hits=[];process=[]
            require(len(v['steps'])==len(ref['tokens'])==4,'missing step')
            for j,step in enumerate(v['steps']):
                require(step['history']==hist and step['inputs']==(hist if j==0 else hist[-1:]) and
                        step['kv_bytes']==len(hist)*32*2*8*128*4 and step['calls']==224,'history/KV')
                require(step['token']==ref['tokens'][j] and
                        sha256_file(root/f'{j}.npy')==step['logits']==ref['hashes'][j],'changed scores')
                bill=resident_ledger(index,plan,order,step['traffic'],step['sources'],slots,j>0)
                require(bill==(WARM[limits] if j else cold),'unexpected compact copy or direct file bytes')
                process.append(step['process_read_bytes'])
                hist.append(step['token']);measured.append(bill);hits.append(dict(Counter(step['sources'])))
            results[root.name]=dict(gib=gib,limits_mib=limits,allocated=alloc,traffic=measured,sources=hits,
                                    host_peak=e['peak'],torch_reserved=v['torch_reserved_peak'],tokens=ref['tokens'],
                                    process_reads=process,process_minus_packet=[v-b[0] for v,b in zip(process,measured,strict=True)])
    return dict(native=NATIVE,quality=QUALITY,table=digest,gpu=GPU,arms=results,
                process_exact=all(not any(v['process_minus_packet']) for v in results.values()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('root','baseline','quality','manifest','table'):parser.add_argument(key,type=Path)
    result=audit(parser.parse_args())
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    # Preserve all evidence (including disagreements); do not silently pass a strict gate.
    raise SystemExit(0 if result['process_exact'] else 1)
