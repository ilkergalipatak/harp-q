"""Check the actual four Mistral token runs against the frozen same-model W6 evidence."""
import argparse
import json
from pathlib import Path
from audit_compact_budget import read, require
from audit_stage_source import model_arms
from harpq.integrity import sha256_file
from harpq.stage_source import matched_decode


def audit(a):
    digest=sha256_file(a.library)
    cases=[('vecStageA','stage'),('vecExtentA','extent'),('vecExtentB','extent'),('vecStageB','stage')]
    arms,warm,logits=model_arms(a,[(name,mode,digest) for name,mode in cases])
    for name,mode in cases:
        u=read(a.root/name/'native.json')
        peaks=u['native_peaks']
        require(peaks['host_slot']==(4 if mode=='extent' else 1)*262144 and peaks['gpu_slot']==262144,
                'wrong staging reservation')
        require(arms[name]['prefill_read_bytes']==u['steps'][0]['ssd_physical']+warm['ssd_physical'],
                'unexpected block reads at prefill')
        groups=u.get('extent_groups',[])
        if mode=='extent':
            # 3*11776 cold packets; warm geometry comes from the independent SQE trace.
            delta=[n-prev for n,prev in zip(groups,[0]+groups[:-1],strict=True)]
            require(delta==[8832]+[6328]*4,'unexpected number of grouped reads')
            arms[name]['groups']=delta
        else:require(not groups,'unexpected extent instrumentation on control')
        arms[name]['pinned']=peaks['host_slot']
        arms[name]['native']=sha256_file(a.root/name/'native.json')
    pairs=[matched_decode(arms['vecStage'+s]['decode_ns'],arms['vecExtent'+s]['decode_ns']) for s in 'AB']
    return dict(arms=arms,pairs=pairs,passed=all(p['passed'] for p in pairs),warm=warm,library=digest,logits=logits)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('prior','ids','root','library','output'):p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args()
    result=audit(a)
    with a.output.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
    print(result['pairs'])
