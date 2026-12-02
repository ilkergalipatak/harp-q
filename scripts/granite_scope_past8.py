"""Score the frozen expert-only Q6 control with history; replay against sealed HARP records."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from audit_granite_control import read,require
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_selected import data
from budget_scope import cgroup,save
from granite_external_run import GGUF,GPU,LIBS,RECORD
from granite_q4_control import Q6
from granite_past_q6 import EXE
from harpq.granite_past import FIT_FOR,PAST_PINS
from harpq.granite_progressive import quality_delta
from harpq.granite_weight_scope import effects,history_contrast,validated_scores
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import check_idle,gpu_lock,verify_admission,verify_cuda_mask

SEAL='683096934c0d51987e49b4d8dabcdb03ab952a6f905224e91cf3522fd9f4f609'
MODEL='d349337d10120e13809de4d367f5c85c87b254d9978ed6e464ebd63b20c17284'
COLD={'A':'77262467d0bf834b704f294405577694023813b1affb9b6a5cbeedf0c88f19b8',
      'B':'74af1c8933ef7465a8f1bae91e673bf0eea925327546772bde4576f48029fa18'}
DYNAMIC={'A':'5e1273cd36fedfb8fc7c5c005d2331733837da5488f8bc3fc96c96e7dfb993c5',
         'B':'1c47d26faafbb68b164e234e5e5e5fa0791411458b8ce12f7f4e0e0630292d08'}
ORIGINS={
    'E':(SEAL,MODEL,COLD),
    'B':('-',GGUF,{'A':'cfb99c05a1cad5d374fb1fab34a940058a2ec2891841e01dc67420c6e0672bf5',
                 'B':'1e70c1fe8aab1d32c1f9f6ae501ead29871c0a203bed80385882874c4ba1c708'}),
    'S':('1d248d1523c0f0b1199d81f66ab46514e802033d867597a5a79b9dfd38bb4aae',
         '396f7fac2264046d2dc88a7f242cdce0242fb3093e23e4597ee14497fac88434',
         {'A':'1b9ae867b04fee225f3e3d52b6f48f52b9e7287441e896bcd9ae18bd054758c9',
          'B':'a1efaa77c2904f80e936b9a2d99e6ef6bdc265c1afff51ddef8af8c6e9259773'})}


def score(a):
    cg=cgroup(6);sp,model,cold=ORIGINS[a.arm]
    if a.arm!='B':
        seal=read(a.seal,sp);require((seal['model'],seal['arm'])==(model,a.arm),'wrong hybrid')
    require(sha256_file(a.model)==model and sha256_file(a.exe)==EXE
            and all(sha256_file(a.libs/k)==v for k,v in LIBS.items()),'worker identities')
    with gpu_lock(GPU):
        idle=check_idle(GPU);verify_cuda_mask(GPU)
        res=dict(model=model,seal=sp,gpu=GPU,exe=EXE,libs=LIBS,inputs=PAST_PINS,idle=idle,layers=4,scope=cg.name)
        for width,mode in ((0,'quality'),(8,'quality-past8')):
            for k,pin in PAST_PINS.items():
                ids=np.asarray(read(a.inputs/(k+'.json'),pin)['rows']);require(ids.shape==(64,73),'wrong histories')
                key=k+str(width);path=a.out/(key+'.bin');log=a.out/(key+'.log')
                with path.open('xb') as f,log.open('xb') as err:
                    subprocess.run([a.exe,a.model,'4',mode],input=' '.join(map(str,ids[:,8-width:].flat)).encode(),
                                   stdout=f,stderr=err,check=True,timeout=600)
                require('offloaded 4/25 layers to GPU' in log.read_text(),'wrong offload')
                validated_scores(np.fromfile(path,RECORD).reshape(64,64),ids)
                res[key]=sha256_file(path);require(width or res[key]==cold[k],'cold scores changed')
        res['peak']=int((cg/'memory.peak').read_text())
        res['events']=dict(line.split() for line in (cg/'memory.events').read_text().splitlines())
        save(a.out/'result.json',res);print(sha256_file(a.out/'result.json'),flush=True)


def audit(a):
    r=read(a.out/'result.json',a.pin);verify_admission(GPU,r['idle'])
    require((r['model'],r['seal'],r['exe'],r['libs'],r['inputs'],r['layers'],r['gpu'])==
            (MODEL,SEAL,EXE,LIBS,PAST_PINS,4,GPU) and 0<r['peak']<=6<<30 and r['scope'].startswith('run-')
            and all(r['events'][k]=='0' for k in ('oom','oom_kill')),'runtime or scope')
    panels={};past=a.prior/'past8-v1'
    for k,base,pin in [('A','dev',DEV),('B','group-dev',GROUP_DEV)]:
        ids=np.asarray(read(past/'inputs'/(k+'.json'),PAST_PINS[k])['rows'])
        require(np.array_equal(ids[:,8:],read(a.prior/base/'panel.json',pin)['rows']),'changed original windows')
        d=past/('dynamic-'+k);h=read(d/'result.json',DYNAMIC[k])
        require((h['arm'],h['gpu'],h['fit'],h['panel'])==('dynamic',GPU,FIT_FOR[k],PAST_PINS[k]),'wrong HARP arm')
        panels[k]={}
        for w in (0,8):
            key=k+str(w);f=a.out/(key+'.bin')
            require(sha256_file(f)==r[key] and (w or r[key]==COLD[k]),'external score identity')
            e=validated_scores(np.fromfile(f,RECORD).reshape(64,64),ids)
            with data(d/f'prefix{w}.npz',h[str(w)]) as z:
                require(np.array_equal(z['targets'],ids[:,9:]),'HARP target mismatch')
                v=z['loss'];he=quality_delta(v,e,64);eh=quality_delta(e,v,64)
            panels[k][str(w)]=dict(harp_ppl=float(np.exp(v.mean())),expert_ppl=float(np.exp(e.mean())),
                harp_over_expert=he,expert_over_harp=eh,equivalent=he['pass_1pct'] and eh['pass_1pct'])
    return dict(panels=panels,targets_per_condition=8192,
                warm_equivalent=all(v['8']['equivalent'] for v in panels.values()),held_out_used=False)


def factorial(a):
    from granite_past_q6 import COLD as q_cold
    groups={'B':a.base,'S':a.shared,'E':a.expert,'Q':a.past/'q6/scores'};arms={};scopes=set()
    for arm in 'BESQ':
        pin={'B':a.base_pin,'S':a.shared_pin,'E':'8b904f95eb3e52f39c2adf7f27c1e85e3329f008d20837768b15d686556d6dcc',
             'Q':'34981eccba0d3cacee5ff7a0a9979c383e174e4610987c75a86ce64043103a46'}[arm]
        r=read(groups[arm]/'result.json',pin)
        require((r['gpu'],r['exe'],r['layers'],r['inputs'])==(GPU,EXE,4,PAST_PINS),'wrong runtime')
        if arm=='Q':require(r['model']==Q6,'wrong standard model');cold=q_cold
        else:
            sp,model,cold=ORIGINS[arm];verify_admission(GPU,r['idle'])
            require((r['model'],r['seal'],r['libs'])==(model,sp,LIBS) and 0<r['peak']<=6<<30 and
                    r['scope'].startswith('run-') and r['scope'] not in scopes and
                    all(r['events'][k]=='0' for k in ('oom','oom_kill')),'wrong scope')
            scopes.add(r['scope'])
        arms[arm]={}
        for k,p in PAST_PINS.items():
            ids=np.asarray(read(a.past/'inputs'/(k+'.json'),p)['rows'])
            for w in (0,8):
                key=k+str(w);f=groups[arm]/(key+'.bin')
                require(r[key]==sha256_file(f) and (w or r[key]==cold[k]),'wrong raw scores')
                arms[arm][key]=validated_scores(np.fromfile(f,RECORD).reshape(64,64),ids)
    out={}
    for k in PAST_PINS:
        c,v=({arm:a[k+str(w)] for arm,a in arms.items()} for w in (0,8))
        out[k]=dict(past0=effects({i:float(x.mean()) for i,x in c.items()}),
                    past8=effects({i:float(x.mean()) for i,x in v.items()}),
                    contrast=history_contrast(c,v))
    return dict(panels=out,expert_reduction_both=all(x['contrast']['expert']['upper95']<0 for x in out.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='mode',required=True)
    b=s.add_parser('score')
    for k in ('model','seal','exe','libs','inputs','out'):b.add_argument(k,type=Path)
    b.add_argument('--arm',choices=list(ORIGINS),default='E')
    b=s.add_parser('audit');b.add_argument('out',type=Path);b.add_argument('prior',type=Path);b.add_argument('pin')
    b=s.add_parser('factorial')
    for k in ('base','shared','expert','past'):b.add_argument(k,type=Path)
    b.add_argument('base_pin');b.add_argument('shared_pin')
    a=p.parse_args()
    if a.mode=='score':score(a)
    else:print(json.dumps((audit if a.mode=='audit' else factorial)(a),sort_keys=True,allow_nan=False))
