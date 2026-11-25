"""Offline replay: fixed/compact AB–BA Mistral W6 and independent TinyLlama W4 logits."""
import argparse
import json
from pathlib import Path
import re
import numpy as np

from audit_memory_envelope import bound, packet_plan, read, IDS_SHA, PREVIOUS, RECEIPT_SHA
from audit_packet_prefill import GOLD, RECEIPTS
from harpq.integrity import sha256_file
from harpq.memory_envelope import measured_intervals
from harpq.streamed_protocol import PROMPTS


def require(condition,message):
    if not condition:raise ValueError(message)


def scored(path,digest,shape):
    a=np.load(bound(path,digest),allow_pickle=False)
    require(a.dtype==np.float32 and a.shape==shape and np.isfinite(a).all(),'invalid logits')
    return a


def audit(a):
    q=a.quality;b=a.root
    prior=read(bound(b/'audit.json','590e423e918c1320fce441753c1455b693f5d5252e2b946b5ad4c6f7bc3b9d41'))['harp4']
    refhash=read(bound(q/'result.json',PREVIOUS))['rows']['w6']['logits_sha256']
    gold=np.load(bound(q/'w6/logits.npy',refhash),mmap_mode='r',allow_pickle=False)[0,:16]
    ids=np.load(bound(q/'protocol/ids.npy',IDS_SHA),allow_pickle=False)[0,:16].tolist()
    full=b/'fixtures/full';r=read(bound(full/'receipt.json',RECEIPT_SHA))
    manifest=read(bound(full/'weights/manifest.json',r['manifest_sha256']))
    arms={};scopes=set();last=0
    for name in ('fixedA','compactA','compactB','fixedB'):
        compact=name.startswith('compact');d=b/name
        s=read(d/'scope.json');u=read(d/'native.json')
        require((s['arm'],s['host_gib'],s['limit'],s['swap'],s['gpu_mib'],s['cache_mib'],s['ids'],s['rc'])
                ==('harp',4,4<<30,0,2560,[256,1280],ids,0) and s['file_pages']>0 and
                s['cold_resident_pages']==s['events']['oom_kill']==0 and 0<s['peak']<=s['limit'] and
                s.get('ram_layout','fixed')==('compact' if compact else 'fixed'),'wrong envelope: '+name)
        require(s['cgroup'].endswith('.service') and s['cgroup'] not in scopes and s['launch']>last,'run ordering')
        scopes.add(s['cgroup'])
        clients=set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',(d/'logs/server.log').read_text()))
        require(len(clients)==1,'MPS client count')
        bound(d/'stderr',s['stderr'])
        events=[list(map(int,line.split())) for line in bound(d/'stdout',s['stdout']).read_text().splitlines()]
        times=measured_intervals(events,u['io'],u['probe'],s['launch']);last=events[-1][-1]
        cold=packet_plan(manifest,256,1280,False,compact)[0]
        warm,used=packet_plan(manifest,256,1280,True,compact)
        require(u['events']==events and u['ids']==ids and u['receipt']==RECEIPT_SHA and
                u['steps']==[cold]+[warm]*4 and u['occupied']==[256<<20,used if compact else 1280<<20]
                and u['kv_bytes']==19*262144,'wrong weights, KV or packet ledger')
        require(times['decode_read_bytes']==[warm['ssd_physical']]*3,'block reads differ from packet ledger')
        require(u['logits']==prior['logits'],'not bit-identical to previous fixed run')
        y=scored(d/'logits.npy',u['logits'],(19,32000))
        require(np.allclose(y[:16],gold,atol=.002,rtol=.002) and np.array_equal(y[:16].argmax(-1),gold.argmax(-1))
                and y[15:].argmax(-1).tolist()==times['tokens'],'independent W6 mismatch')
        arms[name]=dict(**times,warm=warm,occupied=u['occupied'],peak=s['peak'],logits=u['logits'],
                        max_abs=float(np.abs(y[:16]-gold).max()),scope=sha256_file(d/'scope.json'))
    require(arms['fixedA']['warm']['ssd_physical']-arms['compactA']['warm']['ssd_physical']==555233280,
            'prespecified direct read reduction missed')
    t=a.tiny;d=a.tiny_run;u=read(d/'report.json')
    gold=scored(t/'oracle/1-2-reference.npy',GOLD['tiny'],(7,32000))
    y=scored(d/'logits.npy',u['logits'],(7,32000));rr=read(bound(t/'prepared/receipt.json',RECEIPTS['tiny']))
    catalog=read(bound(t/'prepared/weights/manifest.json',rr['manifest_sha256']))
    require((u['model'],u['mode'],u['budget'],u['ram_layout'],u['prompt'],u['receipt'],u['library'])==
            ('tiny','group','split','compact',list(PROMPTS[1]),RECEIPTS['tiny'],sha256_file(a.library)),
            'wrong TinyLlama run')
    require(np.allclose(y,gold,atol=.002,rtol=.002) and np.array_equal(y.argmax(-1),gold.argmax(-1))
            and u['tokens']==gold[3:].argmax(-1).tolist(),'independent TinyLlama mismatch')
    require(len(u['steps'])==4,'incomplete TinyLlama trajectory')
    for i,step in enumerate(u['steps']):
        expected,occupied=packet_plan(catalog,256,256,i>0,True,154,2)
        require(step['counts']==expected and (step['calls'],step['rows'],step['phase'])==
                (154,1 if i else 4,'decode' if i else 'prompt'),'TinyLlama packet inventory')
    require(u['occupied']==[256<<20,occupied],'TinyLlama residency')
    return dict(mistral=arms,tiny=dict(tokens=u['tokens'],logits=u['logits'],max_abs=float(np.abs(y-gold).max()),
                                       occupied=u['occupied'],warm=expected))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','quality','tiny','tiny-run','library','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();result=audit(a)
    with a.output.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
    for k,v in result['mistral'].items():
        print(k,round(v['launch_to_token_ns']/1e9,3),[round(n/1e9,3) for n in v['decode_ns']],v['decode_read_bytes'])
    print('TinyLlama',result['tiny'])
