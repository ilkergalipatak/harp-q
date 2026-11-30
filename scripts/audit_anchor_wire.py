"""Offline audit of real clock smoke inputs, token emission, independent score rows and scope receipts."""
import argparse
import json
from pathlib import Path
from io import BytesIO
import numpy as np

from audit_anchor_confirmation import GPU,MANIFEST
from audit_anchor_decode import QUALITY
from harpq.anchor_confirmation import EXECUTABLE
from harpq.anchor_shared import SHARED
from harpq.anchor_wire import score_events,encode_request
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from audit_anchor_allocation import GGUF

CAL='65a0cce941bad73970f0064a783f4d0de787d42fcf3c025faf6a844c8ddbf023'
FUSED='605d7004ac69babb3ef42580c1af3c3be7e13ad455f66d303359e05decfefe9d'


def read_score_rows(path,digest,horizon):
    if horizon not in (4,32,48):raise ValueError('unexpected experiment horizon')
    f=BytesIO(bound_bytes(path,digest,4096+horizon*32000*4))
    mat=np.load(f,allow_pickle=False)
    if (f.read(1) or mat.dtype!=np.float32 or mat.ndim!=2 or mat.shape[1]!=32000
            or not 1<=len(mat)<=horizon or not np.isfinite(mat).all()):raise ValueError('invalid oracle rows')
    return mat


def audit(a):
    def load(p):return json.loads(p.read_bytes())
    def need(ok,msg):
        if not ok:raise ValueError(msg)
    root=a.root;ref=root/'oracle';proof=load(ref/'proof.json')
    verify_admission(GPU,proof['idle'])
    table=json.loads(bound_bytes(a.quality,QUALITY,65536))['tables']['chosen']
    need([proof[k] for k in ('control','gguf','panel','quality','table','manifest','gpu')]
         ==[EXECUTABLE,GGUF,CAL,QUALITY,table,MANIFEST,GPU],'oracle provenance')
    if a.long:need(proof.get('harp_replay')=='single full-history causal forward, no KV','long oracle method')
    row=np.load(BytesIO(bound_bytes(a.panel,CAL,65536)),allow_pickle=False)[0].tolist()
    receipts={}
    for arm in ('harp','q4'):
        for mode in ('own','common'):
            tag=f'{arm}-{mode}';req=encode_request(row,32 if a.long else 4,mode)
            mat=read_score_rows(ref/(tag+'.npy'),proof['files'][tag],32 if a.long else 4)
            if arm=='q4':
                need('offloaded 14/33 layers to GPU' in (ref/(tag+'.stderr')).read_text(),'oracle offload')
            for gib in ((2,) if a.long else (2,4)):
                key=f'{tag}-{gib}';f=root/key;r=load(f/'raw.json')
                verify_admission(GPU,r['idle'])
                need(r['rc']==0 and (r['panel'],r['request'],r['row'],r['mode'],r['gpu'])==(CAL,req,0,mode,GPU)
                     and r['client_vram_cap'] is None and r['filesystem_cold_verified'] is False,
                     'wrong smoke or unsafe promotion')
                events=dict(line.split() for line in r['memory_events'].splitlines())
                need(r['cgroup'].startswith('run-') and 0<r['peak']<=r['limit']==gib<<30
                     and r['swap']==0 and all(events[k]=='0' for k in ('oom','oom_kill')),'scope')
                need(sha256_file(f/'stderr')==r['stderr'],'stderr integrity')
                if arm=='q4':
                    need(r['command'][-4:]==['14','16','0','--wire-'+mode] and
                         'offloaded 14/33 layers to GPU' in (f/'stderr').read_text(),'hybrid placement')
                scores=score_events(r['launch'],r['events'],req,mode)
                need(scores==load(f/'scores.json') and mat.argmax(1).tolist()==scores['tokens']
                     and all(x>0 for x in [scores['ttft_ns'],*scores['decode_ns']]),'raw scores/clock parity')
                n=len(scores['tokens'])
                if a.long:
                    earlier=load(root.parent/key/'scores.json')
                    k=len(earlier['tokens'])
                    need(scores['tokens'][:k]==earlier['tokens'] and scores['last_inputs'][:k]==earlier['last_inputs'],
                         'long and short runs disagree on shared prefix')
                if arm=='harp':
                    m=load(f/'model.json')
                    need((m['quality'],m['table'],m['manifest'],m['shared_manifest'],m['fused'])
                         ==(QUALITY,table,MANIFEST,SHARED,FUSED) and m['kv_bytes']==(15+n)*262144
                         and m['shared']==524820480 and m['shared_device']==1049640960 and
                         m['bills']==[[5475663872,5343543296]]+
                         [[4508975104 if gib==2 else 2433875968,4807000064]]*(n-1),'HARP model/traffic')
                receipts[key]=dict(tokens=scores['tokens'],inputs=scores['last_inputs'],stop=scores['stop'],
                                   intervals=n-1,raw=sha256_file(f/'raw.json'),oracle=proof['files'][tag])
    return dict(arms=receipts,oracle=sha256_file(ref/'proof.json'),performance_verdict='ineligible')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','panel','quality'):p.add_argument(k,type=Path)
    p.add_argument('--long',action='store_true')
    print(json.dumps(audit(p.parse_args()),sort_keys=True))
