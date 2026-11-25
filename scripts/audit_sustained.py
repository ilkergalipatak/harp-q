"""Replay one longer Mistral request at two real memory limits, including a conventional Q6_K control."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

import numpy as np

from audit_compact_budget import bound,read,require,scored
from audit_memory_envelope import packet_plan,IDS_SHA,RECEIPT_SHA,Q6
from audit_model_phases import inventory
from harpq.integrity import sha256_file
from harpq.history_lookup import replay_lookup
from harpq.memory_envelope import check_sustained_logits,measured_intervals,replay_sequence,sustained_stop
from harpq.stage_source import opening_count


def audit(a):
    b=a.root;full=b/'fixtures/full';rc=read(bound(full/'receipt.json',RECEIPT_SHA))
    cat=read(bound(full/'weights/manifest.json',rc['manifest_sha256']))
    ids=np.load(bound(a.ids,IDS_SHA),allow_pickle=False)[1,:16].tolist()
    digest=sha256_file(a.library);exe=sha256_file(a.control);bound(b/'mistral-q6_k.gguf',Q6)
    oracle=read(a.oracle/'report.json')
    require(oracle['ids']==ids and oracle['device']=='NVIDIA GeForce RTX 4090' and oracle['receipt']==RECEIPT_SHA
            and oracle['library']==digest and oracle['scope']==sha256_file(b/'sustainedH4/scope.json') and
            oracle['sequence']==replay_sequence(ids,oracle['generated']),'wrong oracle input')
    shape=(len(oracle['sequence']),32000)
    gold=scored(a.oracle/'logits.npy',oracle['logits'],shape)
    scopes=set();arms={};native_hash=None;last=0
    for name,engine,gib,ram in [('sustainedH4','harp',4,1280),('sustainedQ4','q6',4,0),
                                ('sustainedQ2','q6',2,0),('sustainedH2','harp',2,256)]:
        d=b/name;s=read(d/'scope.json')
        require(s['sustained'] and (s['arm'],s['host_gib'],s['gpu_mib'],s['limit'],s['swap'],s['ids'],s['rc'])==
            (engine,gib,2560,gib<<30,0,ids,0) and s['cold_resident_pages']==s['events']['oom_kill']==0 and
            0<s['peak']<=s['limit'] and s['file_pages']>0 and s['launch']>last and s['cgroup'].endswith('.service')
            and s['cgroup'] not in scopes,'unverified envelope or ordering')
        scopes.add(s['cgroup'])
        files=[b/'mistral-q6_k.gguf'] if engine=='q6' else [v for v in full.rglob('*') if v.is_file()]
        require(s['file_pages']==sum((v.stat().st_size+4095)//4096 for v in files),'wrong cold file set')
        clients=set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',(d/'logs/server.log').read_text()))
        require(len(clients)==1,'unexpected MPS client topology')
        err=bound(d/'stderr',s['stderr']).read_text()
        events=[list(map(int,row.split())) for row in bound(d/'stdout',s['stdout']).read_text().splitlines()]
        if engine=='harp':
            u=read(d/'native.json');probe=u['probe'];io=u['io']
        else:
            match=re.findall(r'^scope_malloc (\d+) (\d+)$',err,re.M)
            require(s['control_sha256']==exe and s['cache_mib'] is None and 'offloaded 10/33 layers to GPU' in err and
                    [int(n) for n,_ in match]==[16,2561,16],'wrong Q6 control, layer placement or witness')
            probe=[int(v) for _,v in match];io=[int(v) for v in re.findall(r'^scope_read_bytes (\d+)$',err,re.M)]
        times=measured_intervals(events,io,probe,s['launch'],sustained=True);last=events[-1][-1]
        tokens=times['tokens'];n=len(tokens);extra={}
        if engine=='harp':
            require(s['sources']=='stage' and s['ram_layout']=='compact' and s['cache_mib']==[256,ram] and
                    u['sustained'] and u['receipt']==RECEIPT_SHA and u['ids']==ids and u['library']==digest and
                    u['events']==events and u['source_mode']=='--stage-sources' and tokens==oracle['generated'],
                    'wrong native runner, weights, token trajectory or cache placement')
            cold=packet_plan(cat,256,ram,False,True)[0]
            warm,used=packet_plan(cat,256,ram,True,True);occ=[256<<20,used]
            positions=[8,*range(16,16+n)]
            require(u['steps']==[cold]+[warm]*n and u['occupied']==occ and u['occupancy']==[occ]*(1+n)
                    and u['kv_trace']==[z*262144 for z in positions] and u['kv_bytes']==positions[-1]*262144
                    and times['decode_read_bytes']==[warm['ssd_physical']]*(n-1),'KV, cache or packet traffic drift')
            inv=inventory(cat,ram);cc=opening_count(inv,False,'stage');wc=opening_count(inv,True,'stage')
            require(u['source_opens']==[cc+j*wc for j in range(n+1)],'source opening drift')
            y=scored(d/'logits.npy',u['logits'],shape)
            if native_hash is None:native_hash=u['logits']
            require(native_hash==u['logits'],'different logits across cache budgets')
            extra=dict(parity=check_sustained_logits(y,gold,ids,tokens),native_sha=native_hash,weight_h2d=warm['weight_h2d'],
                       kv_first=16*262144,kv_last=u['kv_bytes'],occupied=occ,source_opens_per_decode=wc,
                       gpu_base_payload=cold['weight_h2d']-warm['weight_h2d'])
            # W6 traverses each base once/token. With the same base policy even perfect packing
            # can add at most the current unused capacity in useful H2D hits per decode token.
            extra['gpu_packing_h2d_ceiling']=occ[0]-extra['gpu_base_payload']
            require(0<=extra['gpu_packing_h2d_ceiling']<=occ[0],'bad GPU storage bound')
        dt=times['decode_ns'];rbytes=times['decode_read_bytes']
        summary=dict(median_ns=median(dt) if dt else None,
                     # Within *this* request, never a population/service percentile.
                     observed_p95_ns=sorted(dt)[math.ceil(.95*len(dt))-1] if len(dt)>=20 else None,
                     decode_bytes_total=sum(rbytes),decode_zero_read_steps=rbytes.count(0))
        arms[name]=dict(**times,**summary,**extra,stop=sustained_stop(tokens),host_gib=gib,host_peak=s['peak'],
                        scope_sha=sha256_file(d/'scope.json'))
    require(arms['sustainedQ4']['tokens']==arms['sustainedQ2']['tokens']==oracle['control_generated'] and
            sha256_file(b/'sustainedQ4/scope.json')==oracle['control_scope'],'Q6 trajectory mismatch')
    return dict(arms=arms,prompt_ids=ids,prompt=oracle['prompt'],harp_text=oracle['continuation'],
                oracle_sha=sha256_file(a.oracle/'report.json'),control_sha=exe,library_sha=digest,
                control_text=oracle['control_text'],offline_lookup=replay_lookup(ids,oracle['generated']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','ids','library','control','oracle','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();result=audit(a)
    with a.output.open('x') as f:json.dump(result,f,allow_nan=False,sort_keys=True)
    for name,v in result['arms'].items():print(name,len(v['tokens']),v['stop'],v['median_ns'],v['decode_bytes_total'])
