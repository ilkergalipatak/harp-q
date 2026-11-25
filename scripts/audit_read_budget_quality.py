"""Offline audit of held-out loss and measured, teacher-forced model costs under a common cap."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from audit_compact_budget import bound,read,require,scored
from audit_memory_envelope import packet_plan
from harpq.integrity import sha256_file
from harpq.memory_envelope import measured_intervals
from harpq.mistral_quality import DATA_SHA,RECEIPT_SHA,token_losses
from harpq.read_budget_quality import IDS_SHA,fresh_starts,paired_gate
from audit_mistral_quality import IDS_SHA as OLD_IDS
from score_llama_control import GGUF,Q6


def audit(a):
    root=a.quality;budget=a.root;lib=sha256_file(a.library);limit=4<<30
    proto=read(root/'inputs/protocol.json')
    old=[i*(292994-129)//7 for i in range(8)]
    require(proto==dict(count=292994,ids=IDS_SHA,data=DATA_SHA,old_ids=OLD_IDS,old_starts=old,
                        receipt=RECEIPT_SHA,starts=fresh_starts(292994,old)),'input protocol mismatch')
    ids=np.load(bound(root/'inputs/ids.npy',IDS_SHA),allow_pickle=False)
    losses={};rows={};spots={}
    for m in ('original','w4','adaptive','w6'):
        d=root/m;r=read(d/'report.json')
        require((r['mode'],r['receipt'],r['ids'],r['device'],r['lib'],r['calls'])==
                (m,RECEIPT_SHA,IDS_SHA,'NVIDIA GeForce RTX 4090',lib,224),'wrong dense run')
        y=np.load(bound(d/'logits.npy',r['logits']),allow_pickle=False,mmap_mode='r')
        require(y.shape==(32,64,32000),'wrong dense geometry')
        val=token_losses(y,ids[:,1:])
        require(np.allclose(val,scored(d/'nll.npy',r['nll'],(32,64)),atol=2e-5,rtol=1e-6),'FP64 loss mismatch')
        losses[m]=val;rows[m]=dict(nll=float(val.mean()),ppl=float(np.exp(val.mean())),logits_sha=r['logits'],
                                   first8_nll=float(val[:,:8].mean()),last56_nll=float(val[:,8:].mean()))
        if m in ('w4','adaptive'):spots[m]=y[[0,31],:19].copy()
    gate=paired_gate(losses['w4'],losses['adaptive'])
    require(np.allclose(losses['w4'][:,:8],losses['adaptive'][:,:8],atol=.002,rtol=.002),
            'common W4 positions disagree')
    for m,h in [('q4_k_m',GGUF),('q6_k',Q6)]:
        d=root/m;r=read(d/'report.json');log=bound(d/'stderr',r['stderr']);raw=bound(d/'logits.f32',r['logits'])
        require((r['mode'],r['gguf'],r['ids'],r['exe'])==(m,h,IDS_SHA,sha256_file(root/'score-control'))
                and 'offloaded 33/33 layers to GPU' in log.read_text() and raw.stat().st_size==32*64*32000*4,
                'wrong external control')
        val=token_losses(np.memmap(raw,dtype='<f4',mode='r',shape=(32,64,32000)),ids[:,1:])
        require(r['windows']==val.mean(axis=1).tolist() and r['nll']==float(val.mean())
                and r['ppl']==float(np.exp(val.mean())),'conventional control loss mismatch')
        rows[m]=dict(nll=r['nll'],ppl=r['ppl'],logits_sha=r['logits'])
    full=budget/'fixtures/full';r=read(bound(full/'receipt.json',RECEIPT_SHA))
    cat=read(bound(full/'weights/manifest.json',r['manifest_sha256']))
    pages=sum((p.stat().st_size+4095)//4096 for p in full.rglob('*') if p.is_file())
    plans={(w,p):packet_plan(cat,256,1280,w,True,stages=p) for w in (False,True) for p in range(1,5)}
    kv=[x for x in cat['matrices'] if x['id'].endswith(('.k_proj','.v_proj'))]
    move=packet_plan({'matrices':kv},0,0,False,True,projections=64,stages=1)[0]['ssd_physical']
    cold,warm=(plans[False,2][0]['ssd_physical'],plans[True,3][0]['ssd_physical'])
    shifted=[cold+move]+[warm]*6+[warm-move]
    require(max(shifted)<=limit and sum(shifted)==cold+7*warm,'cost-neutral follow-up is infeasible')
    timings={};seen=set();last=0
    for name,m,i in [('frontAw','w4',0),('frontAa','adaptive',0),('frontBa','adaptive',31),('frontBw','w4',31)]:
        d=budget/name;s=read(d/'scope.json');u=read(d/'native.json');x=ids[i,:19].tolist()
        require((s['rc'],s['arm'],s['teacher'],s['sample_index'],s['host_gib'],s['gpu_mib'],s['limit'],s['swap'],
                 s['cache_mib'],s['sources'],s['ram_layout'],s['aligned_read_budget_bytes'],s['ids'])==
                (0,'harp',m,i,4,2560,4<<30,0,[256,1280],'stage','compact',limit,x) and s['file_pages']==pages
                and s['cold_resident_pages']==s['events']['oom']==s['events']['oom_kill']==0 and
                0<s['peak']<=s['limit'] and s['launch']>last and s['cgroup'] not in seen
                and s['cgroup'].endswith('.service'),'scope, caps or serial isolation changed')
        bound(d/'stderr',s['stderr']);seen.add(s['cgroup'])
        require(len(set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',
                    (d/'logs/server.log').read_text())))==1,'wrong MPS client count')
        events=[list(map(int,l.split())) for l in bound(d/'stdout',s['stdout']).read_text().splitlines()]
        t=measured_intervals(events,u['io'],u['probe'],s['launch']);last=events[-1][-1]
        require((u['events'],u['ids'],u['receipt'],u['library'],u['teacher'],u['kv_bytes'])==
                (events,x,RECEIPT_SHA,lib,'--teacher-'+m,19*262144) and
                len(u['steps'])==len(u['read_steps'])==len(u['block_reads'])==5,'worker trace mismatch')
        for j,(c,step,actual) in enumerate(zip(u['steps'],u['read_steps'],u['block_reads'],strict=True)):
            warm=j>0;quotes=[plans[warm,p][0]['ssd_physical'] for p in range(1,5)]
            p=3 if warm and m=='adaptive' else 2
            require(step==dict(phase='prompt' if j<2 else 'decode',members=[0],columns=8 if j<2 else 1,
                    quotes=quotes,prefix=p,charged=actual,completed=actual,fallback_projections=0) and
                    actual==quotes[p-1]<=limit and c==plans[warm,p][0],'physical traffic or precision mismatch')
        require(t['decode_read_bytes']==u['block_reads'][2:] and u['occupied']==[256<<20,plans[True,2][1]],
                'external accounting mismatch')
        y=scored(d/'logits.npy',u['logits'],(19,32000));gold=spots[m][int(i!=0)]
        require(np.allclose(y,gold,atol=.002,rtol=.002) and np.array_equal(y.argmax(-1),gold.argmax(-1))
                and y[15:].argmax(-1).tolist()==t['tokens'],'native reference, teacher inputs or events mismatch')
        timings[name]=dict(**t,blocks=u['block_reads'],weight_h2d=[c['weight_h2d'] for c in u['steps']],
                           max_abs=float(np.abs(y-gold).max()),
                           host_peak=s['peak'],scope=sha256_file(d/'scope.json'))
    return dict(quality=rows,gate=gate,runs=timings,library=lib,ids=IDS_SHA,
                unexecuted_equal_byte_plan=dict(shifted=shifted,third_stage_kv=move,total=sum(shifted)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('quality','root','library','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();res=audit(a)
    with a.output.open('x') as f:json.dump(res,f,sort_keys=True,allow_nan=False)
    print({m:r['nll'] for m,r in res['quality'].items()},res['gate']['wins'],res['gate']['ci95'])
