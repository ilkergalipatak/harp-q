"""Cold first use of the *same* 24 matrices, ordinary global v2 vs lazy expert v2."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from check_lazy_experts import SET_SHA,ORACLE_AUDIT,save
from check_routed_experts import CountedSession,bind_experts,block_bytes,inputs,make_router,require
from harpq.integrity import sha256_file
from harpq.lazy_experts import LazyExperts,bound_bytes
from harpq.mixtral_plan import CONFIG_SHA


FLAT_SHA='6704ebec48c25776d7b2de90bfbba7ac1b9ea1e8ed31c386a34c5636ea893279'
ARMS=('flatA','lazyA','lazyB','flatB')


def identical(a):
    flat=json.loads(bound_bytes(a.flat/'manifest.json',FLAT_SHA,65536))
    tree=json.loads(bound_bytes(a.packages/'expert-set.json',SET_SHA,65536))
    experts=[json.loads(bound_bytes(a.packages/f'expert-{i}/manifest.json',v['manifest_sha256'],65536))
             for i,v in enumerate(tree['experts'])]
    require(flat['matrices']==[m for e in experts for m in e['matrices']],'different matrix catalog')
    total=0
    for entry in flat['packs']:
        h=sha256();name=entry['name']
        for i in range(8):
            with (a.packages/f'expert-{i}'/name).open('rb') as f:
                while b:=f.read(1<<20):h.update(b)
        require(h.hexdigest()==entry['sha256']==sha256_file(a.flat/name), 'different actual pack payloads')
        total+=entry['size']
    return total


def run(a):
    import torch
    from budget_scope import cold_private
    from harpq.torch_projection import ProjectionSession
    from harpq.streamed_expert import RoutedPacketLinear  # import both adapters before measuring
    from mistral_mixed_inputs import device_settings
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';device_settings()
    require(sha256_file(a.metadata/'config.json')==CONFIG_SHA and a.arm in ARMS,'wrong config or arm')
    out=a.out/a.arm;out.mkdir(mode=0o700)
    with torch.inference_mode():
        block=make_router(a.metadata);x=inputs(2,[(6,2)]);torch.cuda.synchronize()
        lazy=a.arm.startswith('lazy');root=a.packages if lazy else a.flat
        files=sorted(p for p in root.rglob('*') if p.is_file())
        require(len(files)==(57 if lazy else 7),'wrong cold fixture')
        pages=cold_private(root,files)
        def native(path):return ProjectionSession(a.library,path,0,0,reuse_stage_source=True)
        initial=block_bytes()
        if lazy:session=LazyExperts(root,SET_SHA,torch.cuda.current_device(),native)
        else:
            bound_bytes(root/'manifest.json',FLAT_SHA,65536);session=native(root)
        with session:
            monitor=CountedSession(session);st=bind_experts(block,monitor);st.prefix=3
            setup=block_bytes()-initial
            steps=[];outputs=[]
            for _ in range(2):
                monitor.calls.clear();monitor.block_deltas.clear()
                before=block_bytes()
                y,logits=block(x.unsqueeze(0));torch.cuda.synchronize();end=block_bytes()
                require(torch.equal(logits,x[:,:8]),'different router')
                outputs.append(y[0]);steps.append(dict(process=end-before,total=end-initial,calls=monitor.calls.copy()))
            opens=session.opens.copy() if lazy else None
        for i,y in enumerate(outputs):np.save(out/f'{i}.npy',y.cpu().numpy(),allow_pickle=False)
    save(out/'report.json',dict(arm=a.arm,setup=setup,cold_pages=pages,steps=steps,opens=opens,
         library=sha256_file(a.library),gpu=torch.cuda.get_device_name()))


def audit(a):
    total=identical(a)
    require(sha256_file(a.prior/'audit/report.json')==ORACLE_AUDIT,'wrong prior audit')
    prior=json.loads((a.prior/'audit/report.json').read_bytes())['steps']['single-w6']
    expected=json.loads((a.prior/'stream/report.json').read_bytes())['steps']['single-w6']['calls']
    require(prior['physical']==sum(c['ssd_physical'] for c in expected),'wrong expected packet trace')
    arms={}
    for arm in ARMS:
        d=a.out/arm;r=json.loads((d/'report.json').read_bytes());first,repeat=r['steps']
        lazy=arm.startswith('lazy')
        root=a.packages if lazy else a.flat
        expected_pages=sum((f.stat().st_size+4095)//4096 for f in root.rglob('*') if f.is_file())
        require((r['arm'],r['gpu'],r['library'],r['cold_pages'])==(arm,'NVIDIA GeForce RTX 4090',
                sha256_file(a.library),expected_pages) and r['opens']==([0,0,1,0,0,0,1,0] if lazy else None),
                'different library, device, cold file coverage or routing')
        require(all(s['calls']==expected and sha256_file(d/f'{i}.npy')==prior['stream_sha']
                    for i,s in enumerate((first,repeat))) and repeat['process']==prior['physical']
                and first['total']>=r['setup']+first['process'] and repeat['total']>=first['total']+repeat['process'],
                'output or byte ledger mismatch')
        require(first['total']>=prior['physical']+(total//4 if lazy else total),'cold read lower bound')
        arms[arm]=dict(first=first['total'],setup=r['setup'],repeat=repeat['process'],pages=expected_pages)
    # Preregistered: at least half the process storage bytes through first W6 result in both pairs.
    savings=[1-arms['lazy'+i]['first']/arms['flat'+i]['first'] for i in 'AB']
    return dict(arms=arms,pack_bytes=total,savings=savings,passed=all(v>=.5 for v in savings))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('run','audit','identity'))
    p.add_argument('--arm',choices=ARMS)
    for k in ('flat','packages','metadata','library','prior','out'):p.add_argument('--'+k,type=Path)
    a=p.parse_args()
    if a.mode=='run':run(a)
    elif a.mode=='identity':print(identical(a))
    else:
        result=audit(a);print(json.dumps(result,sort_keys=True));raise SystemExit(0 if result['passed'] else 1)
