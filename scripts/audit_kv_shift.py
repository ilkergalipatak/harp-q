"""Compare complete measured packet histories and independent per-position language-model loss."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from audit_compact_budget import bound,read,require,scored
from audit_memory_envelope import packet_plan
from harpq.chunk_codec import ChunkLayout
from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA,token_losses
from kv_shift_data import inputs,study,PROTOCOL
from score_llama_control import GGUF,Q6


def quality_controls(root,lib):
    digest,ids=inputs(root,'confirm');out={}
    for m in ('original','q4_k_m','q6_k'):
        d=root/m;r=read(d/'report.json')
        require(r['mode']==m and r['ids']==digest,'wrong comparison split')
        if m=='original':
            require((r['receipt'],r['calls'],r['device'],r['lib'])==
                    (RECEIPT_SHA,224,'NVIDIA GeForce RTX 4090',lib),'wrong original reference')
            y=np.load(bound(d/'logits.npy',r['logits']),allow_pickle=False,mmap_mode='r')
            require(y.shape==(32,64,32000),'incomplete original scores')
        else:
            raw=bound(d/'logits.f32',r['logits'])
            require(r['gguf']=={'q4_k_m':GGUF,'q6_k':Q6}[m] and
                    r['exe']=='e21a6a6f35624a85a7734f4976e0a2beb774262a113ffad292b6c43e7d789c2c' and
                    raw.stat().st_size==32*64*32000*4 and
                    'offloaded 33/33 layers to GPU' in bound(d/'stderr',r['stderr']).read_text(),'wrong GGUF control')
            y=np.memmap(raw,dtype='<f4',mode='r',shape=(32,64,32000))
        val=token_losses(y,ids[:,1:])
        if m=='original':
            require(np.allclose(val,scored(d/'nll.npy',r['nll'],(32,64)),rtol=1e-6,atol=2e-5),'original loss mismatch')
        else:require(val.mean(axis=1).tolist()==r['windows'] and val.mean()==r['nll'],'GGUF loss mismatch')
        out[m]=dict(nll=float(val.mean()),ppl=float(np.exp(val.mean())),logits=r['logits'])
    return out


def audit(a):
    root=a.root;b=a.budget;lib=sha256_file(a.library);limit=4<<30
    result={'cal':study(root,'cal',a.library)}
    controls={}
    if result['cal']['gate']['pass']:
        result['confirm']=study(root,'confirm',a.library)
        controls=quality_controls(root,lib)
    else:
        require(not (root/'confirm').exists(),'confirmation scored after a failed calibration gate')
    _,ids=inputs(root,'cal');x=ids[0,:64].tolist();full=b/'fixtures/full'
    r=read(bound(full/'receipt.json',RECEIPT_SHA));cat=read(bound(full/'weights/manifest.json',r['manifest_sha256']))
    pages=sum((p.stat().st_size+4095)//4096 for p in full.rglob('*') if p.is_file())
    plans={(warm,p):packet_plan(cat,256,1280,warm,True,stages=p) for warm in (False,True) for p in range(1,5)}
    geoms={};kv=set()
    for m in cat['matrices']:
        chunks=list(ChunkLayout(tuple(m['original_shape']),m['group_size'],m['total_stage_count'],
                                m['chunk_tile_columns']).chunks())
        geoms[m['id']]=np.array([len(chunks),sum(c.physical_bytes for c in chunks),sum(c.logical_bytes for c in chunks),0,0])
        if m['id'].endswith(('.k_proj','.v_proj')):kv.add(m['id'])
    ext=sum((geoms[n] for n in kv),start=np.zeros(5,dtype=np.int64));third=int(ext[1])
    require(len(geoms)==224 and len(kv)==64 and third==73400320,'wrong model geometry')
    routes={};runs={};cgroups=set();last=0
    for arm,name in [('uniform','shiftUniform'),('shift','shiftEarly')]:
        d=b/name;s=read(d/'scope.json');u=read(d/'native.json')
        require((s['rc'],s['arm'],s['kv_shift'],s['sample_index'],s['ids'],s['host_gib'],s['limit'],s['swap'],
                 s['gpu_mib'],s['cache_mib'],s['ram_layout'],s['sources'],s['aligned_read_budget_bytes'])==
                (0,'harp',arm,0,x,4,4<<30,0,2560,[256,1280],'compact','stage',limit) and
                s['cold_resident_pages']==s['events']['oom']==s['events']['oom_kill']==0 and s['file_pages']==pages
                and 0<s['peak']<=s['limit'] and s['launch']>last and s['cgroup'].endswith('.service') and
                s['cgroup'] not in cgroups,'invalid scoped execution')
        last=s['launch'];cgroups.add(s['cgroup']);bound(d/'stderr',s['stderr'])
        require(len(set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',
                                   (d/'logs/server.log').read_text())))==1,'not a single MPS client')
        events=[list(map(int,l.split())) for l in bound(d/'stdout',s['stdout']).read_text().splitlines()]
        require((u['ids'],u['device'],u['probe'],u['receipt'],u['lib'],u['arm'],u['occupied'])==
                (x,'NVIDIA GeForce RTX 4090',[0,2,0],RECEIPT_SHA,lib,arm,[256<<20,plans[True,2][1]])
                and len(u['steps'])==len(events)==8,'missing source or worker evidence')
        per=[];disk=[];h2d=[];logical=[];schedule=[]
        for g,step in enumerate(u['steps']):
            warm=g>0;base=3 if warm else 2;quotes=[plans[warm,p][0]['ssd_physical'] for p in range(1,5)]
            adjustment=(int(g==0)-int(g==7)) if arm=='shift' else 0
            expected=plans[warm,base][0].copy()
            for k,idx in [('requests',0),('chunks',0),('ssd_physical',1),('ssd_logical',2),('weight_h2d',2)]:
                expected[k]+=int(ext[idx])*adjustment
            expected['status_d2h']+=4*int(ext[0])*adjustment
            charged=expected['ssd_physical']
            require(step['counts']==expected and 0<charged<=limit and step['charged']==step['block']==charged and
                    events[g]==[g,charged,charged] and step['group']==g and step['quotes']==quotes
                    and step['kv']==8*(g+1)*262144 and step['ns']>0,'projection ledger or KV mismatch')
            ledger={};n3=0
            for n,p,*c in step['records']:
                require(n in geoms and n not in ledger and p==base+(adjustment if n in kv else 0)
                        and len(c)==5 and c[0]==p*geoms[n][0],'wrong projection or precision')
                ledger[n]=np.array(c,dtype=np.int64);n3+=int(p==3)
            require(ledger.keys()==geoms.keys() and
                    np.array_equal(sum(ledger.values()),[expected[k] for k in
                    ('requests','ssd_physical','weight_h2d','gpu_hits','ram_hits')]),'incomplete matrix accounting')
            per.append(ledger);disk.append(charged);h2d.append(expected['weight_h2d'])
            logical.append(expected['ssd_logical']);schedule.append(n3)
        y=scored(d/'logits.npy',u['logits'],(64,32000))
        report=read(root/'cal/report.json')
        gold=np.load(bound(root/'cal'/(arm+'.npy'),report['outputs'][arm]['logits']),mmap_mode='r',allow_pickle=False)[0]
        require(np.allclose(y,gold,atol=.002,rtol=.002) and np.array_equal(y.argmax(-1),gold.argmax(-1)),
                'independent per-position reference disagrees')
        routes[arm]=per
        runs[arm]=dict(ssd=disk,h2d=h2d,w6_matrices=schedule,total_ssd=sum(disk),total_h2d=sum(h2d),
                       total_ssd_logical=sum(logical),aligned_read_amplification=sum(disk)/sum(logical),
                       elapsed_groups_ns=[step['ns'] for step in u['steps']],
                       max_abs=float(abs(y-gold).max()),matching_positions=64,scope=sha256_file(d/'scope.json'),
                       native=sha256_file(d/'native.json'))
    for g in range(8):
        for n,extent in geoms.items():
            signed=(int(g==0)-int(g==7)) if n in kv else 0
            require(np.array_equal(routes['shift'][g][n]-routes['uniform'][g][n],signed*extent),
                    'a different matrix paid for the requested transfer')
    require(runs['shift']['total_ssd']==runs['uniform']['total_ssd']==32131952640 and
            runs['shift']['total_h2d']==runs['uniform']['total_h2d'],'global byte inequality')
    return dict(quality=result,confirmation_controls=controls,runs=runs,protocol=PROTOCOL,library=lib,kv_residual=third)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','budget','library','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();r=audit(a)
    with a.output.open('x') as f:json.dump(r,f,sort_keys=True,allow_nan=False)
    print([(s,x['gate']['pass'],x['gate']['mean_delta'],x['gate']['wins']) for s,x in r['quality'].items()])
