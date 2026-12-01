"""Run or replay the registered Granite full-model compact vs framed one-read-ahead gate."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from uuid import UUID
from audit_granite_compact_native import audit as serial_audit,reuse_exact
from audit_granite_full64 import reference_inputs,worker
from audit_granite_pair import ledger
from audit_marian_bands import GPU,read,require
from harpq.granite_full64_ahead import clock_metrics
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import check_idle,gpu_lock,verify_admission,verify_cuda_mask
from qualify_granite_compact_native import CAT,CONTROL,PANELS,PRIOR

SERIAL='827a1fd531ec4c8795a1b9f1694d35391aff09905c15c568d9a5cfcd546f16a9'
REPORT='c4b303fc0f14b4c4b38126195c97237e5523f64ae2c035c0c864e00520dca5e5'
READY=CONTROL+'PASS HQGC0001 selected read-ahead, physical tail, staged corruption and truncation\n'
EXE='build/native/cuda/harpq_granite_full'


def roster(clock):
    if not clock:return [(p,b,'q-ahead') for p in PANELS for b in ('tight','wide')]
    return [('regression',b,f'p{i}-{arm}') for b,seq in (
        ('tight',('framed','compact','compact','framed')),('wide',('compact','framed','framed','compact')))
        for i,arm in enumerate(seq)]


def same_output(r,prior):
    for k in ('scores','routes','history_sha','inputs','map_sha','prompt_sha','io'):
        require(r[k]==prior[k],'candidate and same-representation reference differ: '+k)


def encoded(obj):
    return (json.dumps(obj,sort_keys=True,allow_nan=False)+'\n').encode()


def basis(ctx,serial,portable):
    report=serial_audit(serial,ctx,SERIAL,portable=portable)
    require(sha256(encoded(report)).hexdigest()==REPORT,'compact serial admission did not reproduce')
    # serial_audit above has replayed and pinned the old reference, common and qualification ledgers.
    panels={}
    for i,p in enumerate(PANELS):
        old=ctx/PRIOR[i];common=ledger(old/'common.sha256')
        panels[p]=(old,common,reference_inputs(old,common,'confirmation' if i else True),ledger(old/'qual.sha256'))
    return panels,ledger(serial/'workers.sha256')


def phase(d,ctx,serial,data,*,clock,run,seal=None,qualified=None,portable=False):
    name='clock' if clock else 'qual'
    rp=d/(name+'.sha256');table={}
    if not run:
        require(sha256_file(rp)==seal,'wrong '+name+' ledger');table=ledger(rp)
    elif rp.exists():raise ValueError('phase already sealed')
    used={}
    def check(path):
        h=sha256_file(d/path)
        if not run:require(table.get(path)==h,'missing or changed '+path)
        used[path]=h;return h
    panels,serial_pins=data
    require(check('compact.idx')==CAT and (d/'control.log').read_text()==READY,'physical controls')
    check('control.log')
    for b in ('tight','wide'):check(b+'/'+EXE)
    if clock:
        require(qualified and qualified['exact'] and not qualified['latency'],'no qualifying phase')
        for b in ('tight','wide'):require(used[b+'/'+EXE]==qualified['executables'][b],'new decoder since qualification')
    results={};groups=set();epoch=None;end=0;timings={'tight':[],'wide':[]}
    if run and not clock:
        for p in PANELS:
            (d/p/'input').mkdir(parents=True)
            with (d/p/'input/prompts.txt').open('xb') as f:f.write((panels[p][0]/'input/prompts.txt').read_bytes())
            for b in ('tight','wide'):(d/p/b).mkdir()
    for p in PANELS:
        require(check(p+'/input/prompts.txt')==panels[p][1]['input/prompts.txt'],'different prompts')
    with gpu_lock(GPU) if run else nullcontext():
        for p,b,tag in roster(clock):
            label=f'{p}/{b}/{tag}';directory=d/label;old,common,inputs,old_qual=panels[p]
            compact=not tag.endswith('-framed');ep=used[b+'/'+EXE] if compact else common[b+'/'+EXE]
            idle=label+'-idle.json'
            if run:
                samples=check_idle(GPU);verify_cuda_mask(GPU)
                with (d/idle).open('xb') as f:
                    f.write(encoded(dict(gpu=samples,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())))
                subprocess.run(['bash',d/'src/scripts/run_granite_compact_native.sh',d.parents[4],ctx,d,p,b,ep,tag],check=True)
            obs=read(d/idle,check(idle));verify_admission(GPU,obs['gpu']);boot=str(UUID(obs['boot']))
            require(epoch in (None,boot),'different boot within phase');epoch=boot
            key=f'{b}/{tag}/period.json';pin=check(p+'/'+key);r=read(directory/'period.json',pin)
            if compact:
                k=f'{p}/{b}/q-serial/period.json';baseline=serial/k;prior_pin=serial_pins[k]
            else:
                k=f'{b}/q-ahead/period.json';baseline=old/k;prior_pin=old_qual[k]
            baseline_row=read(baseline,prior_pin);same_output(r,baseline_row)
            if portable:
                for fn,k in (('scores.bin','scores'),('routes.bin','routes'),('io.txt','io')):
                    reuse_exact(baseline.parent/fn,directory/fn,r[k])
            x,_,times=worker(d/p,b,tag,common|{key:pin,b+'/'+EXE:ep},inputs,ahead=True,compact=compact)
            require(tuple(x[k] for k in ('exact_scores','ordered_layer_routes','exact_consumed_ids','exact_argmax'))
                    ==(640,15360,640,640),'failed numerical gate: '+label)
            require(json.loads((directory/'scope.json').read_text())=={k:r[k] for k in ('group','host_cap','swap','exe')}
                    and [s for s in (directory/'native.log').read_text().splitlines() if s.startswith('GNCERT')]
                    ==['GNCERT '+('HQGI0001 208936' if compact else 'HQGF0001 1572904')],'invalid scoped admission')
            expected_peak=json.loads((old/'qualification.json').read_text())['workers'][b+'/q-ahead']['device_peak']
            require(x['device_peak']==expected_peak and x['staged']>0,'changed peak or no reads overlapped')
            lo,hi=r['interval_ns'];group=r['group']
            require(group.startswith('run-') and group not in groups and end<=lo<hi,'overlap or reused worker')
            groups.add(group);end=hi
            results[label]=dict(**x,period=pin,group=group,interval=[lo,hi])
            if clock:timings[b].append(times)
            if run:print('qualified',label,flush=True)
    if run:
        with rp.open('x') as f:
            for k,h in sorted(used.items()):print(h,k,sep='  ',file=f)
    else:require(used==table,'unexpected ledger entries')
    out=dict(exact=True,latency=clock,serial=SERIAL,ledger=sha256_file(rp),boot=epoch,workers=results,
             executables={b:used[b+'/'+EXE] for b in timings})
    if clock:
        out['qualification']=qualified['ledger']
        out['budgets']={b:clock_metrics(times,b) for b,times in timings.items()}
        out['passes']=all(row['passes'] for row in out['budgets'].values())
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for s in ('study','context','serial'):p.add_argument(s,type=Path)
    p.add_argument('--run',action='store_true');p.add_argument('--clock',action='store_true')
    p.add_argument('--qualification-sha');p.add_argument('--clock-sha');p.add_argument('--portable',action='store_true')
    a=p.parse_args();require(not(a.run and a.portable),'no reference payloads in live worker')
    d=a.study.resolve();ctx=a.context.resolve();serial=a.serial.resolve();data=basis(ctx,serial,a.portable)
    q=phase(d,ctx,serial,data,clock=False,run=a.run and not a.clock,seal=a.qualification_sha,portable=a.portable)
    if a.clock:
        require((d/'qual-result.json').read_bytes()==encoded(q),'prior qualification changed')
        result=phase(d,ctx,serial,data,clock=True,run=a.run,seal=a.clock_sha,qualified=q,portable=a.portable)
    else:result=q
    if a.run:
        with (d/(('clock' if a.clock else 'qual')+'-result.json')).open('xb') as f:f.write(encoded(result))
    else:print(encoded(result).decode(),end='')
