"""Pair raw counter/timing witnesses with the correct precision history for each RAM limit."""
import argparse
from functools import lru_cache
from pathlib import Path
import re
import statistics

import numpy as np
from audit_compact_budget import bound,read,require
from audit_memory_envelope import packet_plan
from harpq.integrity import sha256_file
from harpq.memory_envelope import measured_intervals
from harpq.mistral_quality import token_losses
from harpq.repaired_envelope import PACKAGE,FAMILY,UPPER_IDS,CONTROL,case,spans,hybrid_layers
from harpq.upper_holdout import UPPER_PROTOCOL
from run_mistral_pilot import save
from score_llama_control import GGUF,Q6
from score_upper_holdout import LIB,EXE

UPPER_AUDIT='67c5c169e8cb2a0683c232b52e6d16e63e9878214271eb2d6a74156f6b931ffa'


def quality(root):
    ids=np.load(bound(root/'inputs/ids.npy',UPPER_IDS),allow_pickle=False)
    q=read(bound(root/'audit.json',UPPER_AUDIT))
    require((q['protocol'],q['family'],q['library'],q['targets'])==(UPPER_PROTOCOL,FAMILY,LIB,4096),'wrong quality study')
    m=read(root/'history/report.json')
    require((m['mode'],m['package'],m['ids'],m['library'])==('quality',PACKAGE,UPPER_IDS,LIB),'wrong mixed quality')
    s=m['reports']['4'];y=np.load(bound(root/'history/host4.npy',s['logits']),mmap_mode='r',allow_pickle=False)
    require(y.shape==(64,64,32000) and s['spans']==[list(v) for v in spans(4,64)],'wrong mixed history')
    v=token_losses(y,ids[:,1:]);g=np.load(bound(root/'history/nll.npy',s['nll']),allow_pickle=False)
    require(g.dtype==np.float32 and g.shape==v.shape and np.allclose(v,g,atol=2e-5,rtol=2e-5),'wrong adaptive losses')
    w=read(bound(root/'repaired/report.json',q['reports']['repaired']))['data']['2']
    z=np.load(bound(root/'repaired/p2-logits.npy',w['logits']),mmap_mode='r',allow_pickle=False)
    require(np.allclose(y[:,:8],z[:,:8],atol=.002,rtol=.002),'first eight positions are not W4')
    return dict(ppl=dict(w4=q['ppl']['repaired2'],mixed=float(np.exp(v.mean())),
                q4=q['ppl']['q4_k_m'],q6=q['ppl']['q6_k']),mixed_nll=float(v.mean()),
                first8_max_abs=float(abs(y[:,:8]-z[:,:8]).max()),upper=sha256_file(root/'audit.json'),
                mixed=sha256_file(root/'history/report.json'))


def matched_controls(root):
    p=read(bound(root/'inputs/protocol.json',UPPER_PROTOCOL));q=read(bound(root/'audit.json',UPPER_AUDIT))
    out={}
    for arm,digest in [('q4_k_m',GGUF),('q6_k',Q6)]:
        totals=[];agree=0;reports=[]
        for j,idh in enumerate(p['halves']):
            name=f'{arm}{j}';d=root/('hybrid-'+name);r=read(d/'report.json');reports.append(sha256_file(d/'report.json'))
            raw=bound(d/'logits.f32',r['logits']);err=bound(d/'stderr',r['stderr']).read_text()
            layers=hybrid_layers(arm);shape=(32,64,32000)
            require((r['mode'],r['gguf'],r['exe'],r['ids'],r['gpu_layers'])==(arm,digest,EXE,idh,layers) and
                    f'offloaded {layers}/33 layers to GPU' in err and 'NVIDIA GeForce RTX 4090' in err and
                    'CPU_Mapped model buffer' in err and 'CUDA0 model buffer' in err and raw.stat().st_size==32*64*32000*4,
                    'wrong hybrid quality control')
            ids=np.load(bound(root/'inputs'/f'half{j}.npy',idh),allow_pickle=False)
            y=np.memmap(raw,mode='r',dtype='<f4',shape=shape);v=token_losses(y,ids[:,1:])
            require((r['windows'],r['ppl'],r['nll'])==(v.mean(1).tolist(),float(np.exp(v.mean())),float(v.mean())),
                    'hybrid scores do not reproduce')
            old=read(bound(root/name/'report.json',q['reports'][name]))
            z=np.memmap(bound(root/name/'logits.f32',old['logits']),mode='r',dtype='<f4',shape=shape)
            agree+=int((y.argmax(-1)==z.argmax(-1)).sum());totals.append(v)
        nll=float(np.concatenate(totals).mean())
        out[arm]=dict(layers=layers,ppl=float(np.exp(nll)),nll=nll,top1_matches_fullgpu=agree,
                      delta_nll_vs_fullgpu=nll-q['nll'][arm],reports=reports)
    return out


def audit(a):
    b=a.root;full=b/'fixtures/full';r=read(bound(full/'receipt.json',PACKAGE))
    cat=read(bound(full/'weights/manifest.json',r['manifest_sha256']))
    bound(b/'prefix-control',CONTROL);bound(b/'fixtures/q4.gguf',GGUF);bound(b/'mistral-q6_k.gguf',Q6)
    bound(a.library,LIB);q=quality(a.quality);hybrid=matched_controls(a.quality)
    ids=np.load(bound(a.quality/'inputs/ids.npy',UPPER_IDS),allow_pickle=False)[0,:16].tolist()
    oracle=read(a.oracle/'report.json')
    require((oracle['mode'],oracle['package'],oracle['library'],oracle['ids'])==('greedy',PACKAGE,LIB,UPPER_IDS),'wrong oracle')
    @lru_cache(maxsize=None)
    def plan(ram,warm,p):return packet_plan(cat,256,ram,warm,True,stages=p)[0]
    rows=[];seen=set();a_tokens={};end=0
    for host in (2,4):
        for arm,rep in [('harp','A'),('q4','A'),('q6','A'),('q6','B'),('q4','B'),('harp','B')]:
            _,ram,native=case(host,arm);d=b/f'{arm}{host}{rep}';s=read(d/'scope.json')
            files=(sorted(f for f in full.rglob('*') if f.is_file()) if native else
                   [b/('fixtures/q4.gguf' if arm=='q4' else 'mistral-q6_k.gguf')])
            require((s['arm'],s['host_gib'],s['limit'],s['swap'],s['gpu_mib'],s['rc'],s['ids'],s['fixture_control'],
                    s['repaired_study'],s['cache_mib'])==(arm,host,host<<30,0,2560,0,ids,CONTROL,PACKAGE,
                    [256,ram] if native else None) and 0<s['peak']<=s['limit'] and s['launch']>end
                    and s['cold_resident_pages']==s['events']['oom_kill']==s['events']['oom']==0
                    and s['file_pages']==sum((f.stat().st_size+4095)//4096 for f in files)
                    and s['cgroup'].endswith('.service') and s['cgroup'] not in seen,'invalid memory, order or cold state')
            seen.add(s['cgroup']);evt=[list(map(int,v.split())) for v in bound(d/'stdout',s['stdout']).read_text().splitlines()]
            err=bound(d/'stderr',s['stderr']).read_text()
            clients=set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',(d/'logs/server.log').read_text()))
            require(len(clients)==1,'unexpected GPU clients')
            ex={}
            if native:
                u=read(d/'native.json');g=oracle['reports'][str(host)];x=g[rep]
                require(s['aligned_read_budget_bytes']==4<<30 and s['sources']=='extent' and s['ram_layout']=='compact'
                        and (u['ids'],u['events'],u['receipt'],u['library'],u['kv_bytes'])==(ids,evt,PACKAGE,LIB,19*262144)
                        and x['source']==sha256_file(d/'native.json') and len(u['steps'])==len(u['read_steps'])==5,
                        'wrong native model or traffic')
                z=np.load(bound(d/'logits.npy',u['logits']),allow_pickle=False)
                y=np.load(bound(a.oracle/f'host{host}.npy',g['logits']),allow_pickle=False)
                require(y.shape==(1,19,32000) and z.shape==y[0].shape and z.dtype==y.dtype==np.float32
                        and g['spans']==[list(t) for t in spans(host,19)] and np.allclose(z,y[0],atol=.002,rtol=.002)
                        and np.array_equal(z.argmax(-1),y[0].argmax(-1)) and z[15:].argmax(-1).tolist()==[v[1] for v in evt]
                        and x['max_abs']==float(abs(z-y[0]).max()),'incomplete independent history replay')
                for i,(counter,step,observed) in enumerate(zip(u['steps'],u['read_steps'],u['block_reads'],strict=True)):
                    quotes=[plan(ram,i>0,p)['ssd_physical'] for p in (1,2,3,4)]
                    p=max(p for p in (2,3) if quotes[p-1]<=4<<30)
                    require(p==(3 if host==4 and i else 2) and counter==plan(ram,i>0,p)
                            and step==dict(phase='prompt' if i<2 else 'decode',members=[0],columns=8 if i<2 else 1,
                            prefix=p,quotes=quotes,charged=quotes[p-1],completed=quotes[p-1],fallback_projections=0)
                            and observed>=quotes[p-1],'budget selection or physical transfer mismatch')
                probe=u['probe'];io=u['io'];ex=dict(ssd=[c['ssd_physical'] for c in u['steps']],
                    h2d=[c['weight_h2d'] for c in u['steps']],prefix=[c['prefix'] for c in u['read_steps']],
                    native_blocks=u['block_reads'],torch_peak=u['torch_peak'],max_abs=x['max_abs'])
            else:
                probes=re.findall(r'^scope_malloc (\d+) (\d+)$',err,re.M)
                require([int(k) for k,v in probes]==[16,2561,16] and f'offloaded {14 if arm=="q4" else 10}/33 layers to GPU' in err
                        and 'CPU_Mapped model buffer' in err and 'CUDA0 model buffer' in err,'unexpected GGUF placement')
                probe=[int(v) for k,v in probes];io=list(map(int,re.findall(r'^scope_read_bytes (\d+)$',err,re.M)))
            t=measured_intervals(evt,io,probe,s['launch']);end=evt[-1][-1]
            require(2 not in t['tokens'][:-1] and a_tokens.setdefault((arm,host),t['tokens'])==t['tokens'],'early EOS or unstable repeat')
            rows.append(dict(name=d.name,**t,**ex,peak=s['peak'],scope=sha256_file(d/'scope.json'),
                             decode_median_ns=statistics.median(t['decode_ns'])))
    return dict(quality=q,hybrid=hybrid,oracle=sha256_file(a.oracle/'report.json'),rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','quality','oracle','library','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();v=audit(a);save(a.out,v);print(v['quality']['ppl'],len(v['rows']))
