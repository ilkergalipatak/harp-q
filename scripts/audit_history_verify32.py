"""Reconstruct all eight warm/cold traffic ledgers and compare every committed score to serial W4."""
import argparse
from functools import lru_cache
from pathlib import Path
import re
import numpy as np

from audit_compact_budget import bound,read,require
from audit_memory_envelope import packet_plan
from budget_scope import save
from harpq.demand_witness import weight_traffic
from harpq.history_lookup import committed_groups
from harpq.integrity import sha256_file
from harpq.memory_envelope import check_sustained_logits,measured_intervals
from harpq.repaired_envelope import auth32_name,UPPER_IDS,PACKAGE,CONTROL,DEMAND_TABLE
from history_verify32 import cases,name
from sustained_auth import LIBS

MEASURED='521bdb2ab382b3ed8cccd7fb7f27a1dba1471985cbc6abdcfe95963667583c51'
DENSE='2fe5fca66a1364402b447f65271e6521c67d96fc2022b0c8b778967f484e9782'


def observations(a,schedule,prior,*,retain_failures=False):
    ids=np.load(bound(a.ids,UPPER_IDS),allow_pickle=False)
    full=a.root/'fixtures/full';w=full/'weights';meta=read(bound(full/'receipt.json',PACKAGE))
    catalog=read(bound(w/'manifest.json',meta['manifest_sha256']))
    bound(w/'demand.sha256',DEMAND_TABLE);bound(a.root/'prefix-control',CONTROL)
    pages=sum((f.stat().st_size+4095)//4096 for f in full.rglob('*') if f.is_file())
    @lru_cache(maxsize=8)
    def plan(warm,p):return packet_plan(catalog,256,256,warm,True,stages=p)[0]
    seen=set();last=0
    for row,lane,rep in schedule:
        k=name(row,lane,rep);d=a.root/k
        if retain_failures and not (d/'scope.json').is_file():
            yield row,lane,k,dict(failure='missing scope'),None,None
            continue
        s=read(d/'scope.json')
        if retain_failures and s['rc']!=0:
            bound(d/'stderr',s['stderr']);bound(d/'stdout',s['stdout'])
            yield row,lane,k,dict(failure='worker failed',rc=s['rc'],scope=sha256_file(d/'scope.json')),None,None
            continue
        u=read(d/'native.json')
        prompt=ids[row,:16].tolist()
        expected=dict(arm='harp',auth32_row=row,ids=prompt,limit=2<<30,host_gib=2,gpu_mib=2560,
                      cache_mib=[256,256],swap=0,rc=0,repaired_study=PACKAGE,fixture_control=CONTROL,
                      sustained=True,ram_layout='compact',sources='extent',auth_workers='helper',opening='demand',
                      file_pages=pages,cold_resident_pages=0,aligned_read_budget_bytes=4<<30)
        require(all(s[k]==v for k,v in expected.items()) and s.get('history_verify',False)==(lane=='verify')
                and not s.get('phases') and s['events']['oom']==s['events']['oom_kill']==0 and
                0<s['peak']<=s['limit'] and s['cgroup'].endswith('.service') and s['cgroup'] not in seen and
                s['launch']>last,'incorrect scope, ordering or OOM')
        seen.add(s['cgroup']);bound(d/'stderr',s['stderr'])
        e=[list(map(int,l.split())) for l in bound(d/'stdout',s['stdout']).read_text().splitlines()]
        t=measured_intervals(e,u['io'],u['probe'],s['launch'],sustained=True);last=e[-1][-1]
        clients=set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',(d/'logs/server.log').read_text()))
        require(len(clients)==1 and u['events']==e and u['ids']==prompt
                and u['receipt']==PACKAGE and u['library']==LIBS['helper'] and u['source_mode']=='--extent-sources'
                and u['sustained'] and u['opening']=='demand' and u['pack_hash_backend']=='openssl'
                and 0<u['session_ns']<=t['setup_ns'] and 0<=u['session_read_bytes']<75916903,
                'wrong target, MPS or opening envelope')
        n=len(e);pos=15+n;trace=u.get('verification')
        if lane=='verify':
            widths,positions=committed_groups(prompt,t['tokens'],trace,32)
            proposed=sum(len(g['draft']) for g in trace);accepted=sum(g['accepted'] for g in trace)
        else:
            require(trace is None,'unrequested draft verification')
            widths=[1]*(n-1);positions=list(range(17,pos+1));proposed=accepted=0
        cols=[8,8,*widths];nf=len(cols)
        require(u['kv_trace']==[p*262144 for p in [8,16,*positions]] and u['kv_bytes']==pos*262144 and
                u['native_peaks']==prior['native_peaks'] and u['occupied']==prior['occupied'] and
                u['occupancy']==[prior['occupied']]*nf,'changed buffer or active KV envelope')
        for key in ('source_opens','extent_groups','parallel_auth_groups'):
            cold=prior[key][0];warm=prior[key][1]-cold
            require(u[key]==[cold+i*warm for i in range(nf)],'changed native group path: '+key)
        for i,(width,step,c,io) in enumerate(zip(cols,u['read_steps'],u['steps'],u['block_reads'],strict=True)):
            qs=[plan(i>0,p)['ssd_physical'] for p in range(1,5)]
            require(qs[1]<=4<<30<qs[2] and c==plan(i>0,2) and io>=c['ssd_physical'] and
                    step==dict(columns=width,charged=qs[1],completed=qs[1],prefix=2,quotes=qs,members=[0],
                               phase='prompt' if i<2 else 'decode',fallback_projections=0),'changed weight ledger')
        native=np.load(bound(d/'logits.npy',u['logits']),allow_pickle=False)
        record=dict(decode_passes=len(widths),proposed=proposed,accepted=accepted,emitted=n,
                     completion_ns=last-s['launch'],first_ns=t['launch_to_token_ns'],traffic=weight_traffic(u['steps']),
                     process_forward_bytes=sum(u['block_reads']),cgroup_peak=s['peak'],torch_peak=u['torch_peak'],
                     logical_kv_final=u['kv_bytes'],peak_trial_positions=max([pos,*[g['trial'] for g in trace or []]]),
                     scope=sha256_file(d/'scope.json'),
                     native=sha256_file(d/'native.json'),logits=u['logits'])
        yield row,lane,k,record,t['tokens'],native


def anchor(a,frozen):
    key=auth32_name(7,'helper','A')
    return read(bound(a.root/key/'native.json',frozen[key]['native']))


def audit(a):
    frozen=read(bound(a.proof/'measured.json',MEASURED))['rows']
    oracle=read(bound(a.proof/'dense/report.json',DENSE))['reports']
    ids=np.load(bound(a.ids,UPPER_IDS),allow_pickle=False)
    hashes={};rows={};pairs={}
    for row,lane,k,rec,tokens,native in observations(a,cases(),anchor(a,frozen)):
        key=auth32_name(row,'helper','A');checked=frozen[key]
        require(tokens==checked['tokens'],'wrong greedy history')
        ref=np.load(bound(a.proof/f'dense/row{row}.npy',oracle[str(row)]['logits']),allow_pickle=False)
        serial=np.load(bound(a.root/key/'logits.npy',checked['logits']),allow_pickle=False)
        scores=[check_sustained_logits(native,other,ids[row,:16].tolist(),tokens) for other in (ref[0],serial)]
        require(all(sc['all_position_argmax_matches']==15+len(tokens) for sc in scores) and
                hashes.setdefault((row,lane),rec['logits'])==rec['logits'] and
                (lane!='serial' or rec['logits']==checked['logits']),'logits not repeatable or equal to target')
        rows[k]=dict(rec,scores=dict(dense=scores[0],serial=scores[1]))
    for row in (7,31):
        for rep in ('A','B'):
            serial,ver=[rows[name(row,l,rep)] for l in ('serial','verify')]
            reduction=1-ver['completion_ns']/serial['completion_ns']
            pairs[str(row)+rep]=dict(completion_reduction_pct=100*reduction,
                time_gate=ver['completion_ns']*100<=serial['completion_ns']*(95 if row==31 else 105),
                expected_counts=(ver['decode_passes'],ver['proposed'],ver['accepted'])==
                                ((31,1,0) if row==7 else (23,11,8)),
                saved={k:serial['traffic'][k]-ver['traffic'][k] for k in ('aligned_bytes','logical_bytes','h2d_bytes')})
    return dict(frozen=MEASURED,oracle=DENSE,rows=rows,pairs=pairs,
                passed=all(p['time_gate'] and p['expected_counts'] for p in pairs.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','ids','proof','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();save(a.out,audit(a))
