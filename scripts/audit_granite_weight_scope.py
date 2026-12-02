"""Replay the four-way parameter-scope contrast using only receipts and raw score files."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import read,require
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_selected import data
from granite_weight_scope import CONTROL,GGUF,Q6,EXE,LIBS,RECORD,GPU
from harpq.granite_weight_scope import effects,experts
from harpq.granite_progressive import quality_delta
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission

HARP=('db5e1c0957be15aac6cf34b4c188a60196ccd0a8dc639eaac46b48cf507ac0c6',
      'c6a2f41f0437a2eded4b987a1ff54c7362f0f1997c4c2579435a84a108353d57')


def audit(root,pr,seals,pins):
    old=pr/'external-granite-v1';roots={'B':old/'bf16-offload-v1/l4','Q':old/'q6-quality-v1/quality'}
    results={k:read(p/'result.json',CONTROL[k]) for k,p in roots.items()}
    sizes={};scopes=set();boots=set();seal=dict(zip('ES',seals,strict=True));meta={}
    for arm,pin in zip('BQES',pins,strict=True):
        p=root/('score-'+arm);r=read(p/'result.json',pin);verify_admission(GPU,r['idle'])
        require(r['arm']==arm and r['exe']==EXE and r['libs']==LIBS and r['gpu']==GPU and r['layers']==4
                and 0<r['peak']<=6<<30 and all(r['events'][k]=='0' for k in ('oom','oom_kill'))
                and r['scope'].startswith('run-') and r['scope'] not in scopes,'runtime or admission')
        scopes.add(r['scope']);boots.add(r['boot']);fixed=p/'fixed.bin'
        require(sha256_file(fixed)==r['fixed'] and np.isfinite(np.fromfile(fixed,'<f4').reshape(14,49152)).all(),'fixed logits')
        if arm in 'BQ':
            require(r['model']==(GGUF if arm=='B' else Q6) and r['seal']=='-' and r['fixed']==results[arm]['fixed']
                    and 'A' not in r and 'B' not in r,'original fixed control changed')
        else:
            s=read(root/(arm+'-gguf')/'seal.json',seal[arm])
            require((s['arm'],s['B'],s['Q'],s['model'])==(arm,GGUF,Q6,r['model']) and r['seal']==seal[arm],'hybrid trust')
            inv={n:(t,h) for n,t,h in s['tensors']};ex=experts()
            require(len(inv)==len(s['tensors'])==242 and ex<=inv.keys()
                    and all(inv[n][0]==('Q6_K' if arm=='E' else 'BF16') for n in ex)
                    and sum(v[0]=='Q6_K' for v in inv.values())==(72 if arm=='E' else 97),'tensor precision partition')
            require(0<sum(s['payload'].values())<=s['size'],'payload size')
            meta[arm]=inv;sizes[arm]=dict(file=s['size'],**s['payload']);roots[arm]=p;results[arm]=r
    require(len(boots)==1 and meta['E'].keys()==meta['S'].keys(),'unmatched controls')
    panels={}
    for i,(panel,panelpin) in enumerate(zip('AB',(DEV,GROUP_DEV),strict=True)):
        ids=np.asarray(read(pr/('dev' if i==0 else 'group-dev')/'panel.json',panelpin)['rows'])
        losses={};require(ids.shape==(64,65),'panel')
        for arm in 'BESQ':
            path=roots[arm]/(panel+'.bin');require(sha256_file(path)==results[arm][panel],'score hash')
            a=np.fromfile(path,RECORD).reshape(64,64)
            require(np.array_equal(a['target'],ids[:,1:]) and np.isfinite(a['loss']).all() and a['loss'].min()>=0
                    and a['pred'].min()>=0 and a['pred'].max()<49152,'target identity')
            losses[arm]=a['loss']
        p=pr/'rtn-mixed-v1'/('dynamic-'+panel);h=read(p/'result.json',HARP[i])
        require((h['gpu'],h['arm'],h['mode'],h['panel'])==(GPU,'dynamic','quality',panelpin),'other HARP policy')
        with data(p/'quality.npz',h['quality']) as z:harp=z['loss']
        by={}
        for name,sl in [('all',slice(None)),('first',slice(0,1)),('suffix',slice(1,None))]:
            means={k:float(v[:,sl].mean()) for k,v in losses.items()}
            by[name]=dict(mean_nll=means,**effects(means))
        h_to_e=quality_delta(harp,losses['E'],64);e_to_h=quality_delta(losses['E'],harp,64)
        panels[panel]=dict(partitions=by,ppl={k:float(np.exp(v.mean())) for k,v in dict(H=harp,**losses).items()},
            harp_over_expert=h_to_e,expert_over_harp=e_to_h,equivalent=h_to_e['pass_1pct'] and e_to_h['pass_1pct'])
    dominant={}
    for name in ('all','first','suffix'):
        x,y=(v['partitions'][name]['dominant'] for v in panels.values())
        dominant[name]=x if x==y else None
    return dict(panels=panels,dominant=dominant,equivalent=all(v['equivalent'] for v in panels.values()),
                sizes=sizes,seals=seals,pins=pins)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('prior',type=Path)
    p.add_argument('seals',nargs=2);p.add_argument('pins',nargs=4);a=p.parse_args()
    print(json.dumps(audit(a.root,a.prior,a.seals,a.pins),sort_keys=True,allow_nan=False))
