"""Replay native traces and the registered two-reader clock without a GPU or model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_granite_cert import CERT
from audit_granite_native_cache import SLOTS,scope
from audit_granite_pair import ledger,read,require,validate_pairs
from audit_marian_bands import GPU
from granite_native_period import feed_history
from granite_pair_clock import orient
from granite_self_feed import verify_choices
from harpq.granite_cert_clock import PANEL,PREVIOUS,clock_jobs,expected_reads
from harpq.granite_frame_seal import check_active
from harpq.granite_native_cache import slot_map
from harpq.granite_workload import clock_panel
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission
from run_granite_cert_clock import request


def sealed(d,measure,pin):
    path=d/('clock.sha256' if measure else 'qualification.sha256')
    require(sha256_file(path)==pin,'unsealed run ledger')
    pins=ledger(path)
    require(set(pins)=={p for b,tag,*_ in clock_jobs(measure)
                        for p in (f'{b}/{tag}/period.json',f'{b}/idle-{tag}.json')},'incomplete ledger')
    return pins


def witness(array,order):
    h=sha256()
    for j in order:h.update(array[j].tobytes())
    return h.hexdigest()


def observe(ctx,job,pins):
    b,tag,arm,k,i=job
    d=ctx/'cert-clock-v1';path=f'{b}/{tag}';folder=d/path;idle=f'{b}/idle-{tag}.json'
    verify_admission(GPU,read(d/idle,pins[idle]))
    panel=read(d/'panel.json',PANEL);data=request(panel,k,i)
    require((d/'views'/f'{k}-{i%2}.txt').read_bytes()==data,'altered view')
    r=read(folder/'period.json',pins[path+'/period.json'])
    require(sha256_file(ctx/'frame-cert-v1/receipts.sha256')==PREVIOUS,'prior receipt')
    exe=ledger(ctx/'frame-cert-v1/receipts.sha256')[b+'/build/native/cuda/harpq_granite_full']
    ranks=read(ctx.parent.parent/'rtn-cache-v1/ranks.json',SLOTS)['frequency']
    table=slot_map(ranks,True,width=1 if b=='tight' else 2)
    log,engine,total=scope(folder,r,table,5,exe,tight=b=='tight')
    require(r['layout']=='paired' and r['positions']==32 and r['input_mode']=='prompt-only-native'
            and r['prompt_sha']==sha256(data).hexdigest() and not any(s.startswith('GNPHASE') for s in log)
            and json.loads((folder/'scope.json').read_text())=={n:r[n] for n in ('group','host_cap','swap','exe')},
            'invalid process identity, view or mode')
    marks=r['startup'];start,end=r['interval_ns']
    keys=['probe','first_position','first_prediction']
    if arm=='B':
        check_active(log);keys.insert(0,'table_ready')
        require(r['frame_certificate_sha256']==CERT and r['supervisor_table_ns']>0,'missing table authentication')
    else:
        require('frame_certificate_sha256' not in r and r['supervisor_table_ns']==0
                and not any(s.startswith('GNCERT') for s in log),'unexpected certificate in baseline')
    stamps=[start]+[marks[n] for n in keys]+[end]
    require(set(marks)==set(keys) and 0<start<end and stamps==sorted(stamps)
            and r['group'].startswith('run-'),'invalid startup witnesses')
    history,ids=feed_history(data,log,32,49152)
    require(history.decode().splitlines()==r['inputs'] and sha256(history).hexdigest()==r['history_sha'],
            'invalid native feedback')
    scores=np.memmap(folder/'scores.bin','<f4',mode='r').reshape(10,32,49152)
    routes=np.memmap(folder/'routes.bin','<i4',mode='r').reshape(10,32,24,8)
    verify_choices(scores,ids)
    def rows(tag,width):
        return np.array([list(map(int,s.split()[1:])) for s in log if s.startswith(tag+' ')],
                        dtype='i8').reshape(10,32,width)
    expected,owned=expected_reads(routes,np.frombuffer(table,'u1').reshape(24,32))
    trace=np.loadtxt(folder/'io.txt',dtype='i8').reshape(10,32,24,8,2,8)
    ranges=rows('GNRANGE',7);sums=validate_pairs(expected,trace,ranges)
    c=rows('GNCACHE',6)
    require(np.array_equal(c[:,:,:2],ranges[:,:,:2]) and np.array_equal(c[:,:,3:5],owned)
            and np.all(c[:,:,2]>=sums[:,:,1]) and np.all(c[:,:,-1]>0),'incorrect residency, OS read or clock')
    order=orient(i);bill=sums[2:,16:].sum(axis=(0,1)).tolist()
    row=dict(scope=r['group'],interval=[start,end],period=pins[path+'/period.json'],exe=exe,
             host_peak=r['peak'],engine_peak=engine,allocation_total=total,
             numerical=[witness(a,order) for a in (scores,routes)],
             trace=witness(trace,order),decode_reads_file_h2d=bill)
    extra=dict(launch_to_ms={k:(v-start)/1e6 for k,v in marks.items()},gross_process_ms=(end-start)/1e6,
               supervisor_table_ms=r['supervisor_table_ns']/1e6,
               scored_prefill_mean_ms=float(c[2:,:16,-1].sum(axis=1).mean()/1e6))
    return row,c[order,16:,-1][2:],extra


def fresh(row,scopes,end):
    g=row['scope'];lo,hi=row['interval']
    require(g not in scopes and end<=lo<hi,'overlapping or reused scope')
    scopes.add(g)
    return hi


def qualify(ctx,pin):
    d=ctx/'cert-clock-v1';pins=sealed(d,False,pin);workers={};scopes=set();end=0
    for job in clock_jobs(False):
        b,t,arm,k,_=job;row,_,_=observe(ctx,job,pins);end=fresh(row,scopes,end)
        workers[f'{b}/{t}']=row
        require(row['numerical']==workers[f'tight/qA-{k}']['numerical'],'changed logits or ordered routes')
        ref=workers[f'{b}/qA-{k}']
        require(all(row[v]==ref[v] for v in ('exe','trace','decode_reads_file_h2d')),'changed physical path')
    return dict(ledger=pin,passed=True,speed_claim=False,panel=PANEL,certificate=CERT,workers=workers)


def clock(ctx,qpin,pin):
    d=ctx/'cert-clock-v1';q=qualify(ctx,qpin)
    require(json.loads((d/'qualification.json').read_bytes())==q,'qualification changed')
    pins=sealed(d,True,pin);qualified=list(q['workers'].values())
    scopes={v['scope'] for v in qualified};end=max(v['interval'][1] for v in qualified)
    times={};workers={};budgets={}
    for job in clock_jobs(True):
        b,t,arm,k,i=job;row,ns,extra=observe(ctx,job,pins);end=fresh(row,scopes,end)
        ref=q['workers'][f'{b}/q{arm}-{k}']
        require(all(row[v]==ref[v] for v in ('numerical','trace','exe','decode_reads_file_h2d')),
                'measured workload differs from qualification')
        times[b,i,k]=ns;workers[f'{b}/{t}']=dict(row,**extra)
    for b in ('tight','wide'):
        panel=np.stack([np.concatenate([times[b,i,k] for k in (0,1)]) for i in range(4)])
        cell=clock_panel(panel,decode_steps=16)
        for old,name,idx in [('zero','ordinary',[0,3]),('frequency','certified',[1,2])]:
            cell[name]=cell.pop(old);cell[name]['median_ms']=float(np.median(panel[idx])/1e6)
        budgets[b]=cell
    return dict(qualification=qpin,ledger=pin,panel=PANEL,workers=workers,budgets=budgets,
                joint_pass=all(v['pass'] for v in budgets.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('context',type=Path)
    p.add_argument('qualification_pin');p.add_argument('--clock-pin');a=p.parse_args()
    result=clock(a.context,a.qualification_pin,a.clock_pin) if a.clock_pin else qualify(a.context,a.qualification_pin)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
