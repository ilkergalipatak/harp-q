"""Audit frozen, independently generated block or full-model evidence offline."""
import argparse
import json
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file
from harpq.mistral_spec import PROMPT_IDS,check_layer_gate
from harpq.streamed_protocol import compare,BUDGETS


def read(p): return json.loads(p.read_text())


def matching(root,ref,s,full,budget):
    receipt=sha256_file(root/('full' if full else 'block')/'receipt.json')
    if (ref['mode']!='reference' or s['mode']!='stream' or s['budget']!=budget or
        ref['full']!=full or s['full']!=full or ref['traffic'] or s['traffic'] or
        ref['receipt_sha256']!=receipt or s['receipt_sha256']!=receipt or
        ref['library_sha256']!=s['library_sha256']): raise ValueError('wrong experiment identity')


def block(root):
    a=root/'block-ref'; b=root/'block-native'
    r=read(a/'report.json'); s=read(b/'report.json'); matching(root,r,s,False,'zero')
    if any(v['calls']!=[7]*4 or v['prefixes']!=[1,2,3,4] or v['seed']!=47104 for v in (r,s)):
        raise ValueError('block coverage')
    errors={}
    with np.load(a/'block.npz',allow_pickle=False) as x,np.load(b/'block.npz',allow_pickle=False) as y:
        for name,shape in [('y',(4,4096)),('k',(4,1,8,128)),('v',(4,1,8,128))]:
            u,v=x[name],y[name]
            if (u.shape!=shape or v.shape!=shape or u.dtype!=np.float32 or v.dtype!=np.float32 or
                not np.isfinite(u).all() or not np.isfinite(v).all() or not np.allclose(v,u,rtol=.002,atol=.002)):
                raise ValueError(f'block {name} failed; max_abs={np.max(np.abs(u-v))}')
            errors[name]=np.max(np.abs(u-v).reshape(4,-1),axis=1).tolist()
    gate=dict(passed=True,prefixes=[1,2,3,4],elements=4096,allclose=[True]*4,
              calls=s['calls'],finite=[True]*4,max_abs=errors,receipt_sha256=s['receipt_sha256'],
              raw_sha256=[sha256_file(d/'block.npz') for d in (a,b)])
    check_layer_gate(gate); return gate


def full(root):
    if block(root)!=read(root/'layer0-pass.json'):
        raise ValueError('saved layer gate differs from independently recomputed block evidence')
    ref=root/'model-ref'; r=read(ref/'report.json'); rows=[]
    for budget,limits in BUDGETS.items():
        path=root/('model-'+budget)
        s=read(path/'report.json'); matching(root,r,s,True,budget)
        steps=len(r['prompt'])+3
        if tuple(r['prompt'])!=PROMPT_IDS: raise ValueError('wrong fixed prompt')
        for run in (s,r):
            if (run['prompt']!=r['prompt'] or len(run['steps'])!=steps or
                any((p['kv_bytes'],p['calls'],p['prefix'])!=((i+1)*262144,224,2)
                    for i,p in enumerate(run['steps']))): raise ValueError('full-model coverage')
        memory=s['native_memory']
        for step in s['steps']:
            c=step['counts']
            if (c['requests']!=23552 or c['chunks']!=23552 or c['status_d2h']!=4*(224+23552)
                    or not 0<c['ssd_logical']<=c['weight_h2d']<=3708235776
                    or not c['ssd_logical']<=c['ssd_physical']<=3795845120):
                raise ValueError('unexpected model-wide packet/traffic accounting')
            if budget=='zero' and (c['gpu_hits'],c['ram_hits'],c['ssd_physical'],c['ssd_logical'],c['weight_h2d'])!=(0,0,3795845120,3708235776,3708235776):
                raise ValueError('zero-cache path did not read all requested weights')
        if (memory['gpu_reserved'],memory['ram_reserved'])!=limits or memory['gpu_slot']!=262144 or memory['host_slot']!=262144:
            raise ValueError('wrong cache/slot reservation')
        result=compare(np.load(ref/'logits.npy',allow_pickle=False),np.load(path/'logits.npy',allow_pickle=False),
                       r['tokens'],s['tokens'],s['prompt'])
        t=read(root/('timing-'+budget)/'report.json')
        if (not t['traffic'] or t['mode']!='stream' or t['budget']!=budget or not t['full']
                or t['receipt_sha256']!=s['receipt_sha256'] or t['library_sha256']!=s['library_sha256']
                or t['prompt']!=s['prompt'] or t['tokens']!=s['tokens'] or t['steps']!=s['steps'] or len(t['intervals_s'])!=4
                or not all(np.isfinite(x) and x>0 for x in t['intervals_s'])): raise ValueError('timing mismatch')
        rows.append(dict(budget=budget,tokens=s['tokens'],text=s['text'],steps=steps,prompt=s['prompt'],
                    intervals_s=t['intervals_s'],step_counts=t['steps'][-1]['counts'],memory=memory,
                    allocated=t['peak_allocated'],rss_kib=t['rss_kib'],**result))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--full',action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args(); result=full(a.root) if a.full else block(a.root)
    data=json.dumps(result,sort_keys=True,allow_nan=False)
    if a.output:
        with a.output.open('x') as f:f.write(data+'\n')
    print(data)
