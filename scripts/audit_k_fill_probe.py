"""Exploratory mechanism check; the same-input least-squares oracle cannot be deployed."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_k_fill import SEAL,POLICY,MANIFEST,bounded,need,sha256_file,verify_admission,GPU
from harpq.k_fill import decode_offset,error_budget


def audit(root,manifest):
    out=root/'out';p=out/'probe/run';f=out/'fit/run';base=out/'base/run'
    run=json.loads((p/'probe.json').read_bytes());b=json.loads((base/'base.json').read_bytes())
    fit=json.loads((f/'fit.json').read_bytes());m=bounded(manifest,MANIFEST)['index'];verify_admission(GPU,run['idle'])
    need(run['tag']=='probe' and run['seal']==SEAL and run['policy']==POLICY and run['gpu']==GPU and
         run['manifest']==MANIFEST and run['fit']==sha256_file(f/'fit.json') and run['coeff']==fit['coeff'] and
         run['aux']==b['aux'] and run['loss']==sha256_file(p/'loss.npy')==b['loss']==sha256_file(base/'loss.npy'),
         'probe changed baseline trajectory')
    expected=[]
    for entry in b['traffic']:
        n=entry[0];expected.append(entry)
        if n in run['coeff']:
            tail=m[n]['size'][2];expected.extend([[n,3,entry[2]+tail,entry[3]+m[n]['shape'][0]*m[n]['shape'][1]//4],
                                                 entry,entry,entry])
    need(run['traffic']==expected,'wrong diagnostic packets')
    result={};worst=0
    for n,h in fit['coeff'].items():
        side=f/(n+'.kfill');need(sha256_file(side)==h,'wrong trained parameter')
        v=decode_offset(side.read_bytes(),n,m[n]['sha'][1],m[n]['shape'][0])
        with np.load(p/(n+'.npz'),allow_pickle=False) as a:
            z=error_budget(a['residual'],a['cross'],a['energy'],v)
            for k in ('learned','half'):
                direct=1-a[k].sum()/a['residual'].sum()
                worst=max(worst,abs(z[k]-direct))
                need(abs(z[k]-direct)<1e-5 and direct<=z['oracle']+1e-5,'dequantized matrix disagrees with slope')
            result[n]=z
    summary={}
    for role in ('attn_v','ffn_down'):
        group=[v for n,v in result.items() if n.split('.')[2]==role]
        need(len(group)==8,'wrong role coverage')
        summary[role]={k:[float(t) for t in np.percentile([v[k] for v in group],[0,50,100])]
                       for k in ('learned','half','oracle')}
    return dict(summary=summary,projections=result,max_difference=worst,trajectory=b['loss'],source=sha256_file(p/'probe.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('manifest',type=Path)
    a=p.parse_args();print(json.dumps(audit(a.root,a.manifest),sort_keys=True,allow_nan=False))
