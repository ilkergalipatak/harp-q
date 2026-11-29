"""CPU-only audit of genuine greedy histories, native KV steps, per-projection traffic and all logits."""
import argparse,json
from pathlib import Path
import numpy as np
from harpq.anchor_decode_check import projection_ledger,check_scores
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_spec import PROJECTIONS,PROMPT_IDS
from harpq.anchor_shared import SHARED
from audit_anchor_confirmation import MANIFEST,GPU,check_table

QUALITY='de9edb0e12711b9f45637f42b15b5ed09598aba808f703eefda79792dea65692'


def audit(a):
    def require(cond,msg):
        if not cond:raise ValueError(msg)
    def read(p):return json.loads(p.read_bytes())
    q=json.loads(bound_bytes(a.quality,QUALITY,65536));m=json.loads(bound_bytes(a.manifest,MANIFEST,1<<20))['matrices']
    sha=q['tables']['chosen'];t=bound_bytes(a.table,sha,224);p=dict(zip(sorted(m),t,strict=True))
    bill=check_table(m,t,4,1);require(bill==q['bill'],'unmatched quality placement')
    order=[f'model.layers.{i}.{op}' for i in range(32) for op in PROJECTIONS]
    k=read(a.root/'kernel.json')
    require(k['gpu']==GPU and [(v['depth'],v['tokens']) for v in k['rows']]==[(i,j) for i in range(1,5) for j in (1,4)]
            and all(0<=v['max_error']<.0002 for v in k['rows']),'kernel oracle')
    def path(arm):return a.root/arm
    records={key:read(path(key)/'result.json') for key in ['oracle','native-4','native-2']}
    for arm,v in records.items():
        require((v['quality'],v['manifest'],v['table'],v['gpu'])==(QUALITY,MANIFEST,sha,GPU) and
                1<=len(v['steps'])<=4,'bad runtime provenance')
    result={}
    for gib in (4,2):
        arm=f'native-{gib}';v=records[arm];ref=records['oracle']
        require(v['mode']=='native' and v['library']==k['library'] and ref['mode']=='oracle' and
                v['shared_manifest']==SHARED and len(set(v['hidden_sources']))==2 and
                v['shared']==524820480 and v['shared_device']==1049640960,'runtime mode/shared provenance')
        mem=v['scope_end'];start=v['scope_start']
        require(start['name']==mem['name'] and start['limit']==mem['limit']==gib<<30 and start['swap_limit']==mem['swap_limit']==0
                and start['peak']<=mem['peak']<=mem['limit'] and mem['events']['oom']==mem['events']['oom_kill']==0,
                'RAM/swap envelope not witnessed')
        hist=list(PROMPT_IDS);all_native=[];scores=[];as_read=[];direct=[];raw_hashes=[]
        for j,(s,r) in enumerate(zip(v['steps'],ref['steps'],strict=True)):
            sent=hist if j==0 else hist[-1:]
            require(s['history']==r['inputs']==r['history']==hist and s['inputs']==sent and r['kv_bytes']==0 and
                    s['kv_bytes']==len(hist)*32*2*8*128*4 and s['calls']==r['calls']==224 and
                    projection_ledger(m,p,order,s['traffic'])==bill,'KV, history or traffic')
            arrays=[]
            for mode,item in [(arm,s),('oracle',r)]:
                f=path(mode)/f'{j}.npy';require(sha256_file(f)==item['logits'],'raw logit digest')
                z=np.load(f,allow_pickle=False);require(z.shape==(len(item['inputs']),32000),'wrong sequence length')
                arrays.append(z)
            x,y=arrays;all_native.append(x)
            scores.append(check_scores(np.concatenate(all_native),y))
            token=int(y[-1].argmax())
            require(s['token']==r['token']==token and (token!=2 or j==len(v['steps'])-1),'greedy mismatch or ignored EOS')
            hist.append(token);raw_hashes.append(s['logits']);as_read.append(s['process_read_bytes'])
            direct.append(sum(t[2] for t in s['traffic']))
        require(len(v['steps'])==4 or hist[-1]==2,'unexpected short generation')
        result[arm]=dict(tokens=hist[len(PROMPT_IDS):],scores=scores,read=direct,process_read=as_read,hashes=raw_hashes,
                         host_peak=mem['peak'],reserved_torch=v['torch_reserved_peak'],buffers=v['buffers'])
    require(result['native-4']['hashes']==result['native-2']['hashes'],'cap changed outputs')
    return dict(bill=bill,quality=QUALITY,kernel=k['library'],arms=result)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ['root','quality','manifest','table']:ap.add_argument(key,type=Path)
    print(json.dumps(audit(ap.parse_args()),sort_keys=True,allow_nan=False))
