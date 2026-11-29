"""Check diagnostic receipts against the primary run and report exclusive synchronized phase clocks."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_k_aux_memory import need,npfile,GPU,verify_admission,sha256_file
from harpq.k_phase import exclusive


def audit(root):
    bench=json.loads((root/'audit.json').read_bytes());results={}
    for g in (2,4):
        name=f'r0-g{g}-p0-x800';prev=root/'out'/name;ref=json.loads((prev/'run.json').read_bytes())
        need(sha256_file(prev/'run.json')==bench['cases'][name]['raw'],'primary comparison changed')
        p=root/f'phase-{g}';r=json.loads((p/'run.json').read_bytes());verify_admission(GPU,r['idle'])
        for k in ('seal','cert','cal','row','extra','gib','gpu','aux','scores','slots','rows','empty'):
            need(r[k]==ref[k],'different experiment')
        npfile(p/'scores.npy',r['scores']);rows=[];other=[]
        need(len(r['steps'])==4,'incomplete diagnostic')
        for s,b in zip(r['steps'],ref['steps'],strict=True):
            for k in ('traffic','sources','count','token','input','kv','occupied'):need(s[k]==b[k],'different computation')
            scope=s['scope'];need(scope['limit']==g*2**30 and not scope['swap'] and not scope['events']['oom_kill'],'budget')
            phases=scope['phases']
            need(len(phases)==224 and all((min(row[:2])>0 if src=='disk' else row[:2]==[0,0])
                 for row,src in zip(phases,s['sources'],strict=True)),'unaccounted packet sources')
            rows.append(exclusive(phases,s['ns']))
            other.append(s['io'][1]-s['io'][0]-sum(t[2] for t in s['traffic']))
        warm=np.mean(np.array(rows[1:],dtype='f8'),axis=0)
        results[g]=dict(first_ms=[t/1e6 for t in rows[0]],warm_ms=(warm/1e6).tolist(),
                        warm_share=(warm/warm.sum()).tolist(),other=other,raw=sha256_file(p/'run.json'))
    return dict(order=['direct_read','copy_and_auth','upload_and_tier','expand','linear','other'],
                budgets=results,measurement='separate synchronized diagnostic, not primary timing')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,allow_nan=False))
