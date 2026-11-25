"""Verify equal-traffic evidence against independent v2 geometry, dense router and source outputs."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from audit_mixtral_block import audit as audit_block
from audit_mixtral_traffic import inventory
from check_routed_experts import require
from harpq.checkpoint_block import ATTN,MOE,checkpoint_calls,compare_block
from harpq.expert_budget_evidence import exhaustive,stage_slots,check_projection
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_plan import validate_block_source
from harpq.moe_demand import GROUPS,group_options
from harpq.moe_open_trace import audit_reads
from harpq.routed_experts import split_read_evidence


def arrays(folder,stem,hashes):
    require(set(hashes)=={'hidden','value','key','router','top2'},'incomplete result')
    out={}
    for name,digest in hashes.items():
        path=folder/f'{stem}-{name}.npy'
        require(sha256_file(path)==digest,'output checksum changed')
        out[name]=np.load(path,allow_pickle=False)
    return out


def replay_budget_baseline(a,kind):
    if a.baseline is None:
        require(kind=='fixture' and a.baseline_library is None,'missing independent block baseline')
        return None  # Legacy fixture proof uses its separately frozen original-report digest.
    base=a.baseline
    require(a.baseline_library is not None and a.original.samefile(base/'original')
            and a.package.samefile(base/'package'),'package and original must belong to the same baseline')
    modes={k:base/k for k in ('stream','oracle','original')}
    result=audit_block(SimpleNamespace(package=a.package,library=a.baseline_library,kind=kind,
                                       receipt_sha=a.receipt_sha,**modes))
    require((base/'audit.json').read_bytes()==json.dumps(result,sort_keys=True,allow_nan=False).encode(),
            'block baseline differs from independent replay')
    return dict(audit=sha256_file(base/'audit.json'),library=sha256_file(a.baseline_library),
                reports={k:sha256_file(v/'report.json') for k,v in modes.items()})


def audit(a):
    root=a.package;r=json.loads(bound_bytes(root/'receipt.json',a.receipt_sha,65536))
    cfg=json.loads(bound_bytes(root/'config.json',r['config_sha256'],65536))
    validate_block_source(a.kind,r,cfg)
    baseline=replay_budget_baseline(a,a.kind)
    group_options(root,a.receipt_sha,'demand',a.pin)
    # Experimental fixture identity is separate from the pinned original source report.
    src_r=json.loads(bound_bytes(a.original/'report.json',a.original_sha,65536))
    require(src_r['kind']==r['kind'] and src_r['receipt']==a.receipt_sha and src_r['mode']=='original','wrong raw control')
    source=arrays(a.original,'p0',src_r['data']['0']['hashes'])
    layouts,_=inventory(root,r)
    bundle=sum(sum(c.physical_bytes for c in l.chunks()) for n,l in layouts.items() if n.startswith(MOE+'experts.0.'))
    device='NVIDIA GeForce RTX 4090';lib=sha256_file(a.library)
    arms={};keys=[f'{h}-{p}' for h in ('tight','roomy') for p in ('round-robin','gate')]
    for mode in ('stream','oracle'):
        z=json.loads((a.out/mode/'report.json').read_bytes())
        require((z['mode'],z['kind'],z['receipt'],z['pin'],z['cost'],z['device'],z['library'])==
                (mode,r['kind'],a.receipt_sha,a.pin,bundle,device,lib) and set(z['results'])==set(keys),'wrong run identity')
        arms[mode]=z
    require(arms['stream']['torch']==arms['oracle']['torch'],'mismatched Torch')
    totals=dict.fromkeys(GROUPS,0);stats={};base=None
    for key in keys:
        env=key.split('-')[0];policy=key[len(env)+1:]
        s=arms['stream']['results'][key];o=arms['oracle']['results'][key]
        native=arrays(a.out/'stream',key,s['hashes']);dense=arrays(a.out/'oracle',key,o['hashes'])
        quality=compare_block(native,dense,source,cfg['hidden_size'],cfg['num_attention_heads'],cfg['num_key_value_heads'])
        fixed={k:s['hashes'][k] for k in ('router','key','value','top2')}
        if base is not None:require(base==fixed,'attention, KV or route changed between equal-budget arms')
        base=fixed;opens=[0]*8;lru=[];rows=[]
        for pos,n,ss,os in zip((0,3),(3,1),s['steps'],o['steps'],strict=True):
            ids=dense['top2'][pos:pos+n].tolist()
            logits=dense['router'][pos:pos+n].astype('f8');sel=np.take_along_axis(logits,np.array(ids),axis=1)
            probs=np.exp(sel-sel.max(1,keepdims=True));probs/=probs.sum(1,keepdims=True)
            slots=stage_slots(n,env);limit=bundle*slots
            choice=exhaustive(ids,probs.tolist(),slots,policy)
            for row in (ss,os):
                require(row['routes']==ids and row['prefix']=={str(e):p for e,p in choice.items()} and row['cap']==limit
                        and np.allclose(row['weights'],probs,rtol=0,atol=2e-6),'choice differs from dense router or enumerator')
            charged=attention=h2d=attention_h2d=0;packet=[]
            for (name,width),call in zip(checkpoint_calls(ids),ss['calls'],strict=True):
                if name in ATTN:p=2
                else:
                    e=int(name.removeprefix(MOE).split('.')[1]);p=choice[e]
                    if e not in lru:
                        if len(lru)==2:lru.pop(0)
                        opens[e]+=1
                    else:lru.remove(e)
                    lru.append(e)
                physical=check_projection(call,name,width,p,layouts[name]);packet.append(physical)
                if name in ATTN:attention+=physical;attention_h2d+=call['weight_h2d']
                else:charged+=physical;h2d+=call['weight_h2d']
            require(ss['opens']==opens and charged==sum(choice.values())*bundle<=limit,'open ledger or byte cap')
            io=split_read_evidence(packet,ss['per_call_block'],ss['block_bytes'],first=True)
            rows.append(dict(routes=ids,prefix=choice,limit=limit,expert_bytes=charged,expert_h2d=h2d,
                        attention_bytes=attention,attention_h2d=attention_h2d,process_bytes=io['process_bytes']))
        totals['attention']+=1
        for e,num in enumerate(opens):totals[GROUPS[e+1]]+=num
        stats[key]=dict(quality=quality,steps=rows,opens=opens)
    for env in ('tight','roomy'):
        for left,right in zip(stats[f'{env}-gate']['steps'],stats[f'{env}-round-robin']['steps'],strict=True):
            require(all(left[k]==right[k] for k in ('routes','limit','expert_bytes','expert_h2d','attention_bytes',
                                                     'attention_h2d')),'not an equal-byte comparison')
    sizes={};tables={}
    for g in GROUPS:
        m=json.loads((root/g/'manifest.json').read_bytes())
        sizes[g]={p['name']:p['size'] for p in m['packs']};tables[g]=44+32*m['packet_count']
    with (a.out/'stream.strace').open() as f:opening=audit_reads(f,root=root,sizes=sizes,opens=totals,tables=tables,mode='demand')
    result=dict(kind=r['kind'],source=r['shard_sha256'],receipt=a.receipt_sha,pin=a.pin,device=device,library=lib,
                torch=arms['stream']['torch'],original_control=a.original_sha,stage_bytes=bundle,opening=opening,
                arms=stats,reports={k:sha256_file(a.out/k/'report.json') for k in arms})
    if baseline is not None:result['baseline']=baseline
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=('pretrained','fixture'),default='fixture')
    for k in ('baseline','baseline-library'):p.add_argument('--'+k,type=Path)
    for k in ('original','library','package','out'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('pin','receipt-sha','original-sha'):p.add_argument('--'+k,required=True)
    a=p.parse_args();result=audit(a)
    with (a.out/'audit.json').open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
