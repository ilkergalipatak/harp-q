"""Bind full-model outputs to the qualified reference and replay host vs GPU phase timings."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_granite_pair import ledger,read,require,scope,SLOTS,slot_map,prompts,feed_history,verify_choices
from audit_marian_bands import GPU
from harpq.granite_phases import phases,rows
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission


def audit(ctx,d,pin):
    old=ctx/'paired-native-v1'
    sealed=ledger(Path(__file__).resolve().parents[1]/'docs/evidence/granite-paired-native.sha256')
    require(sha256_file(old/'receipts.sha256')==sealed['receipts.sha256']
            and sha256_file(d/'receipts.sha256')==pin,'ledger')
    pins=ledger(d/'receipts.sha256')
    require(set(pins)=={f'{b}/{k}' for b in ('tight','wide') for k in
            ('admission.json','build/native/cuda/harpq_granite_full','w0/period.json')},'period set')
    ranks=read(ctx.parent.parent/'rtn-cache-v1/ranks.json',SLOTS)['frequency']
    groups=set();end=0;out={}
    for b in ('tight','wide'):
        tag=b+'/w0';base=old/tag;here=d/tag;key=tag+'/period.json'
        r=read(here/'period.json',pins[key]);ref=read(base/'period.json',sealed[key])
        exe=b+'/build/native/cuda/harpq_granite_full'
        require(sha256_file(d/exe)==pins[exe] and pins[exe]!=sealed[exe],'wrong diagnostic binary')
        verify_admission(GPU,read(d/b/'admission.json',pins[b+'/admission.json']))
        require(r['input_mode']=='prompt-only-native' and r['layout']=='paired' and r['positions']==32 and
                all(r[k]==ref[k] for k in ('positions','scores','routes','io','inputs','history_sha','prompt_sha',
                                            'map_sha','input_mode','layout')),'changed workload or physical output')
        table=slot_map(ranks,True,width=1 if b=='tight' else 2)
        log,peak,_=scope(here,r,table,5,pins[exe],tight=b=='tight')
        start,finish=r['interval_ns']
        require(r['group'].startswith('run-') and r['group'] not in groups and end<=start<finish
                and json.loads((here/'scope.json').read_text())==
                {k:r[k] for k in ('group','host_cap','swap','exe')},'scope identity or overlap')
        groups.add(r['group']);end=finish
        p=prompts(ctx,0);full,choices=feed_history(p,log,32,49152)
        require(sha256(p).hexdigest()==r['prompt_sha'] and full.decode().splitlines()==r['inputs'] and
                sha256(full).hexdigest()==r['history_sha'],'invalid generated history')
        verify_choices(np.memmap(here/'scores.bin','<f4',mode='r').reshape(10,32,49152),choices)
        require(sha256_file(base/'native.log')==ref['log'],'baseline log')
        oldlog=(base/'native.log').read_text().splitlines()
        ranges=rows(log,'GNRANGE',5);cache=rows(log,'GNCACHE',4);baseline=rows(oldlog,'GNCACHE',4)
        raw=rows(log,'GNPHASE',8)
        require(ranges==rows(oldlog,'GNRANGE',5) and all(a[1:3]==o[1:3] and
                a[0]>=v[3] and v[0]==2 and v[1]==v[2]>0 and v[3]>0 for
                a,o,v in zip(cache,baseline,ranges,strict=True)),'read count/file or slot divergence')
        records=[phases(v[-1],t) for v,t in zip(cache,raw,strict=True)]
        times=[];per_prompt=[];file=0;baseline_ns=0
        for j in range(2,10):
            sl=slice(j*32+16,(j+1)*32);batch=records[sl];times.extend(batch)
            per_prompt.append({k:sum(v[k] for v in batch)/16e6 for k in batch[0]})
            file+=sum(v[3] for v in ranges[sl]);baseline_ns+=sum(v[-1] for v in baseline[sl])
        means={k:sum(v[k] for v in times)/128e6 for k in times[0]}
        out[b]=dict(positions=len(times),means_ms=means,per_prompt_ms=per_prompt,
                    baseline_wall_ms=baseline_ns/128e6,file_bytes=file,
                    host_peak=r['peak'],tracked_gpu_peak=peak,scope=r['group'],period=pins[key])
    return dict(ledger=pin,budgets=out)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('context',type=Path);p.add_argument('study',type=Path)
    p.add_argument('pin');a=p.parse_args();print(json.dumps(audit(a.context,a.study,a.pin),sort_keys=True,allow_nan=False))
