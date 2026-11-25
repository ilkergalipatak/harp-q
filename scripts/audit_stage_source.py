"""Check same-library AB/BA source lifetime timings against the frozen compact W6 trace."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from audit_compact_budget import bound,read,require,scored
from audit_packet_prefill import GOLD,RECEIPTS
from audit_memory_envelope import packet_plan,RECEIPT_SHA,IDS_SHA
from audit_model_phases import inventory,PRIOR
from harpq.integrity import sha256_file
from harpq.memory_envelope import measured_intervals
from harpq.stage_source import opening_count,matched_decode
from harpq.streamed_protocol import PROMPTS


def model_arms(a, cases, *, phase_cases=frozenset()):
    prior=read(bound(a.prior,PRIOR))['mistral']['compactA']
    ids=np.load(bound(a.ids,IDS_SHA),allow_pickle=False)[0,:16].tolist()
    full=a.root/'fixtures/full';r=read(bound(full/'receipt.json',RECEIPT_SHA))
    catalog=read(bound(full/'weights/manifest.json',r['manifest_sha256']))
    inv=inventory(catalog)
    cold=packet_plan(catalog,256,1280,False,True)[0]
    warm=packet_plan(catalog,256,1280,True,True)[0]
    arms={};last=0;scopes=set()
    for name,mode,digest in cases:
        d=a.root/name;s=read(d/'scope.json');u=read(d/'native.json')
        require((s['arm'],s['rc'],s['host_gib'],s['limit'],s['swap'],s['gpu_mib'],s['cache_mib'],
                 s['ram_layout'],s['sources'],s['ids'])==('harp',0,4,4<<30,0,2560,[256,1280],'compact',mode,ids)
                and s['file_pages']>0 and s['cold_resident_pages']==s['events']['oom_kill']==0
                and 0<s['peak']<=s['limit'] and s['launch']>last and s['cgroup'].endswith('.service')
                and s['cgroup'] not in scopes and s.get('phases',False)==(name in phase_cases)
                and ((d/'phases.json').is_file() if name in phase_cases else not (d/'phases.json').exists()),
                'wrong envelope')
        scopes.add(s['cgroup']);bound(d/'stderr',s['stderr'])
        require(len(set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',
                                    (d/'logs/server.log').read_text())))==1,'wrong MPS client count')
        events=[list(map(int,line.split())) for line in bound(d/'stdout',s['stdout']).read_text().splitlines()]
        times=measured_intervals(events,u['io'],u['probe'],s['launch']);last=events[-1][-1]
        require(u['library']==digest and u['source_mode']=='--'+mode+'-sources' and u['ids']==ids
                and u['receipt']==RECEIPT_SHA and u['events']==events and times['tokens']==prior['tokens']
                and u['steps']==[cold]+[warm]*4 and u['occupied']==prior['occupied'] and u['kv_bytes']==19*262144
                and times['decode_read_bytes']==[warm['ssd_physical']]*3 and u['logits']==prior['logits'],
                'different binary, weights, logits, KV, cache, direct reads or H2D')
        bound(d/'logits.npy',prior['logits'])
        opens=[opening_count(inv,v,'stage' if mode=='extent' else mode) for v in (False,True,True,True,True)]
        actual=u['source_opens']
        require(len(actual)==5 and [v-prev for v,prev in zip(actual,[0]+actual[:-1],strict=True)]==opens,
                'source opening count differs from manifest prediction')
        arms[name]=dict(**times,source_opens=opens,peak=s['peak'],scope=sha256_file(d/'scope.json'))
    return arms,warm,prior['logits']


def check_tiny(a,digest):
    # Without retention every W4 stage of all 154 projections misses, in four forwards.
    d=a.tiny_run;u=read(d/'report.json')
    require((u['model'],u['mode'],u['budget'],u['direct_source'],u['occupied'],u['source_opens'],u['prompt'],u['library'])
            ==('tiny','group','zero','stage',[0,0],4*154*2,list(PROMPTS[1]),digest),'wrong TinyLlama run')
    t=a.tiny/'prepared';r=read(bound(t/'receipt.json',RECEIPTS['tiny']))
    cat=read(bound(t/'weights/manifest.json',r['manifest_sha256']))
    expected=packet_plan(cat,0,0,False,False,154,2)[0]
    require(u['receipt']==RECEIPTS['tiny'] and len(u['steps'])==4 and all(s['counts']==expected and
            (s['calls'],s['phase'],s['rows'])==(154,'decode' if i else 'prompt',1 if i else 4) for i,s in enumerate(u['steps'])),
            'bad TinyLlama packet trajectory')
    gold=scored(a.tiny/'oracle/1-2-reference.npy',GOLD['tiny'],(7,32000))
    y=scored(d/'logits.npy',u['logits'],gold.shape)
    require(np.allclose(y,gold,atol=.002,rtol=.002) and np.array_equal(y.argmax(-1),gold.argmax(-1))
            and u['tokens']==gold[3:].argmax(-1).tolist(),'TinyLlama dense W4 mismatch')
    return dict(tokens=u['tokens'],logits=u['logits'],max_abs=float(np.abs(y-gold).max()),opens=u['source_opens'])


def audit(a):
    digest=sha256_file(a.library)
    cases=[('sourcePacketA','packet'),('sourceStageA','stage'),('sourceStageB','stage'),('sourcePacketB','packet')]
    arms,warm,logits=model_arms(a,[(name,mode,digest) for name,mode in cases])
    pairs=[matched_decode(arms['sourcePacket'+i]['decode_ns'],arms['sourceStage'+i]['decode_ns']) for i in ('A','B')]
    tiny=check_tiny(a,digest)
    return dict(arms=arms,pairs=pairs,passed=all(p['passed'] for p in pairs),warm=warm,logits=logits,library=digest,tiny=tiny)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('prior','ids','root','library','tiny','tiny-run','output'):p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args();r=audit(a)
    with a.output.open('x') as f:json.dump(r,f,sort_keys=True,allow_nan=False)
    for k,v in r['arms'].items():print(k,v['source_opens'],v['launch_to_token_ns']/1e9,[n/1e9 for n in v['decode_ns']])
    print(r['pairs'],'PASS' if r['passed'] else 'FAIL')
