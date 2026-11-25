"""Verify the two preregistered requests against the manifest, release controls and no-KV dense replay."""
import argparse
from functools import lru_cache
from pathlib import Path
import re
import numpy as np

from audit_compact_budget import bound,read,require
from audit_memory_envelope import packet_plan
from harpq.demand_witness import response32_contrast,weight_traffic
from harpq.integrity import sha256_file
from harpq.memory_envelope import measured_intervals,check_sustained_logits
from harpq.repaired_envelope import PACKAGE,UPPER_IDS,DEMAND_TABLE,CONTROL,auth32_cases,auth32_name
from run_mistral_pilot import save
from sustained_auth import LIBS

SHORT='859da9f8946db708fecc597c2cafe2f12faf5cd8d3738a49a4e10964753f1cda'
DENSE_LIB='2270412041b6a9573460f167ff78ae281f76667dfcb87f05edd4bd830b767002'


def audit(a):
    prior=read(bound(a.prior,SHORT));require(prior['libs']==LIBS,'wrong release controls')
    ids=np.load(bound(a.ids,UPPER_IDS),allow_pickle=False)
    full=a.root/'fixtures/full';weights=full/'weights'
    meta=read(bound(full/'receipt.json',PACKAGE));catalog=read(bound(weights/'manifest.json',meta['manifest_sha256']))
    bound(weights/'demand.sha256',DEMAND_TABLE);bound(a.root/'prefix-control',CONTROL)
    pages=sum((f.stat().st_size+4095)//4096 for f in full.rglob('*') if f.is_file())
    oracle=read(a.oracle/'report.json')
    require((oracle['mode'],oracle['ids'],oracle['package'],oracle['library'])==('auth32',UPPER_IDS,PACKAGE,DENSE_LIB)
            and set(oracle['reports'])=={'7','31'} and ids.shape==(64,65),'wrong independent replay')
    @lru_cache(maxsize=8)
    def plan(warm,p):return packet_plan(catalog,256,256,warm,True,stages=p)[0]
    anchor=read(bound(a.root/'auth-helper2A/native.json',prior['rows']['helper2A']['native']))
    out={};pairs={};hashes={};seen=set();last=0
    for row,lane,rep in auth32_cases():
        name=auth32_name(row,lane,rep);d=a.root/name;s=read(d/'scope.json');u=read(d/'native.json')
        prompt=ids[row,:16].tolist();policy='fast' if lane=='fast' else 'demand';worker='helper' if lane=='helper' else 'serial'
        expected=dict(arm='harp',auth32_row=row,opening=policy,auth_workers=worker,ids=prompt,host_gib=2,limit=2<<30,
                      swap=0,gpu_mib=2560,cache_mib=[256,256],rc=0,sources='extent',ram_layout='compact',sustained=True,
                      cold_resident_pages=0,file_pages=pages,repaired_study=PACKAGE,fixture_control=CONTROL,
                      aligned_read_budget_bytes=4<<30)
        require(all(s[k]==v for k,v in expected.items()) and not s.get('phases') and
                s['launch']>last and s['cgroup'] not in seen and s['cgroup'].endswith('.service') and
                0<s['peak']<=s['limit'] and s['events']['oom']==s['events']['oom_kill']==0,'wrong scope or run order')
        seen.add(s['cgroup']);bound(d/'stderr',s['stderr'])
        e=[list(map(int,line.split())) for line in bound(d/'stdout',s['stdout']).read_text().splitlines()]
        t=measured_intervals(e,u['io'],u['probe'],s['launch'],sustained=True);last=e[-1][-1]
        n=len(e);pos=15+n
        clients=set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',(d/'logs/server.log').read_text()))
        require(len(clients)==1 and (u['ids'],u['receipt'],u['opening'],u['pack_hash_backend'],u['events'],u['library'],
                u['sustained'],u['source_mode'])==(prompt,PACKAGE,policy,'openssl',e,LIBS[worker],True,'--extent-sources')
                and 0<u['session_ns']<=t['setup_ns']
                and (u['session_read_bytes']>=7591690240 if lane=='fast' else 0<=u['session_read_bytes']<75916903),
                'wrong model, driver witness or opening I/O')
        require(u['kv_bytes']==pos*262144 and u['kv_trace']==[p*262144 for p in [8,*range(16,pos+1)]]
                and u['occupancy']==[anchor['occupied']]*(n+1) and u['occupied']==anchor['occupied']
                and u['native_peaks']==anchor['native_peaks'],'KV or buffer envelope changed')
        for key in ('source_opens','extent_groups','parallel_auth_groups'):
            cold=anchor[key][0];warm=anchor[key][1]-cold
            require(u[key]==([0]*(n+1) if key=='parallel_auth_groups' and lane!='helper' else
                             [cold+i*warm for i in range(n+1)]),'changed group schedule: '+key)
        require(len(u['steps'])==len(u['read_steps'])==len(u['block_reads'])==n+1,'incomplete forward accounting')
        for i,(c,step,observed) in enumerate(zip(u['steps'],u['read_steps'],u['block_reads'],strict=True)):
            quotes=[plan(i>0,p)['ssd_physical'] for p in range(1,5)]
            require(c==plan(i>0,2) and quotes[1]<=4<<30<quotes[2] and step==dict(charged=quotes[1],completed=quotes[1],
                    columns=8 if i<2 else 1,phase='prompt' if i<2 else 'decode',members=[0],prefix=2,quotes=quotes,
                    fallback_projections=0) and c['ssd_physical']<=observed,'different physical weight trajectory')
        o=oracle['reports'][str(row)]
        dense=np.load(bound(a.oracle/f'row{row}.npy',o['logits']),allow_pickle=False)
        require(dense.shape==(1,pos,32000) and o['spans']==[[0,pos,2]],'wrong dense history')
        native=np.load(bound(d/'logits.npy',u['logits']),allow_pickle=False)
        scores=check_sustained_logits(native,dense[0],prompt,t['tokens'])
        require(scores['all_position_argmax_matches']==pos and u['logits']==hashes.setdefault(row,u['logits'])
                and o[name]==dict(max_abs=scores['max_abs'],source=sha256_file(d/'native.json')),'changed logits or oracle')
        out[name]=dict(**t,reference=scores,logits=u['logits'],traffic=weight_traffic(u['steps']),kv_bytes=u['kv_bytes'],
                       peak=s['peak'],session_bytes=u['session_read_bytes'],scope=sha256_file(d/'scope.json'),native=o[name]['source'])
    for row in (7,31):
        for rep in ('A','B'):
            pairs[f'{row}{rep}']=response32_contrast({k:out[auth32_name(row,k,rep)] for k in ('fast','serial','helper')})
    return dict(prior=SHORT,oracle=sha256_file(a.oracle/'report.json'),libs=LIBS,rows=out,pairs=pairs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','ids','prior','oracle','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();save(a.out,audit(a))
