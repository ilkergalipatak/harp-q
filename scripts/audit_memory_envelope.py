"""Rebuild the W6 matched-cap report from private raw events, source model and held-out logits."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from audit_mistral_quality import IDS_SHA
from harpq.chunk_codec import ChunkLayout
from harpq.integrity import sha256_file
from harpq.memory_envelope import base_hits, measured_intervals
from harpq.mistral_quality import RECEIPT_SHA
from score_llama_control import GGUF,Q6,PREVIOUS


def read(p):return json.loads(p.read_text())


def bound(p,h):
    if sha256_file(p)!=h:raise ValueError('source changed: '+str(p))
    return p


def packet_plan(catalog,gpu,ram,warm,compact=False,projections=224,stages=3):
    entries=catalog['matrices']
    if len(entries)!=projections or len({e['id'] for e in entries})!=projections:raise ValueError('wrong projection inventory')
    chunks=[]
    for e in entries:
        layout=ChunkLayout(tuple(e['original_shape']),e['group_size'],e['total_stage_count'],e['chunk_tile_columns'])
        chunks.extend((c.logical_bytes,c.physical_bytes) for c in layout.chunks())
    chunks.sort(reverse=True);n=stages*len(chunks)
    gs,rs,occupied=base_hits(chunks if warm else [],gpu*4,ram*4,ram<<20,compact)
    hits=gs+rs
    logical=stages*sum(c[0] for c in chunks);physical=stages*sum(c[1] for c in chunks)
    return dict(chunks=n,requests=n,gpu_hits=len(gs),ram_hits=len(hits)-len(gs),gpu_evictions=0,ram_evictions=0,
                ssd_logical=logical-sum(c[0] for c in hits),ssd_physical=physical-sum(c[1] for c in hits),
                weight_h2d=logical-sum(c[0] for c in gs),status_d2h=4*(projections+n)),occupied


def packets(catalog,gpu,ram,warm):
    return packet_plan(catalog,gpu,ram,warm)[0]


def run(a):
    root=a.root;quality=a.quality;out={};seen={};reference=None
    ids=np.load(bound(quality/'protocol/ids.npy',IDS_SHA),allow_pickle=False)[0,:16].tolist()
    prior=read(bound(quality/'result.json',PREVIOUS))
    gold=np.load(bound(quality/'w6/logits.npy',prior['rows']['w6']['logits_sha256']),
                 mmap_mode='r',allow_pickle=False)[0,:16]
    model=root/'fixtures/full';receipt=read(bound(model/'receipt.json',RECEIPT_SHA))
    catalog=read(bound(model/'weights/manifest.json',receipt['manifest_sha256']))
    bound(root/'fixtures/q4.gguf',GGUF);bound(root/'mistral-q6_k.gguf',Q6)
    for arm,host,r,name in [('harp',2,256,'harp2'),('q4',2,0,'q42'),('q6',2,0,'q62'),
                            ('q6',4,0,'q64'),('q4',4,0,'q44'),('harp',4,1280,'harp4'),('harp',4,256,'harp4small')]:
        d=root/name;s=read(d/'scope.json')
        if ((s['arm'],s['host_gib'],s['limit'],s['gpu_mib'],s['swap'],s['rc'],s['ids'])
                !=(arm,host,host<<30,2560,0,0,ids) or s['file_pages']<=0 or s['cold_resident_pages']!=0 or
                s['events']['oom_kill'] or s['cgroup'] in seen or not s['cgroup'].endswith('.service')):
            raise ValueError('missing or wrong independent scope: '+name)
        seen[s['cgroup']]=True
        events=[list(map(int,l.split())) for l in bound(d/'stdout',s['stdout']).read_text().splitlines()]
        err=bound(d/'stderr',s['stderr']).read_text()
        clients=set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',(d/'logs/server.log').read_text()))
        if len(clients)!=1:raise ValueError('expected one model process on private MPS service')
        ex={}
        if arm=='harp':
            u=read(d/'native.json');probe,io=u['probe'],u['io']
            expected=[packets(catalog,256,r,w) for w in (False,True)]
            if (u['events']!=events or u['ids']!=ids or u['receipt']!=RECEIPT_SHA or
                    u['steps']!=[expected[0]]+[expected[1]]*4 or u['occupied']!=[256<<20,r<<20]
                    or s['cache_mib']!=[256,r] or u['kv_bytes']!=19*262144):
                raise ValueError('wrong weights, cache, KV or packet path')
            y=np.load(bound(d/'logits.npy',u['logits']),allow_pickle=False)
            if (y.dtype!=np.float32 or y.shape!=(19,32000) or not np.isfinite(y).all()
                    or not np.allclose(y[:16],gold,atol=.002,rtol=.002) or not np.array_equal(y[:16].argmax(-1),gold.argmax(-1))
                    or y[15:].argmax(-1).tolist()!=[e[1] for e in events] or
                    (reference is not None and not np.array_equal(y,reference))):
                raise ValueError('native/independent W6 or cross-budget logits mismatch')
            reference=y;ex=dict(packet_bytes=expected[1],kv_bytes=u['kv_bytes'],native=u['native_peaks'],
                                torch_peak=u['torch_peak'],max_abs=float(np.abs(y[:16]-gold).max()),logits=u['logits'])
        else:
            probes=re.findall(r'^scope_malloc (\d+) (\d+)$',err,re.M)
            if [int(k) for k,v in probes]!=[16,2561,16]:raise ValueError('invalid allocation sequence')
            probe=[int(v) for k,v in probes];io=list(map(int,re.findall(r'^scope_read_bytes (\d+)$',err,re.M)))
            layers=14 if arm=='q4' else 10
            buffers={k:float(v) for k,v in re.findall(r'(\S+) model buffer size\s*=\s*([\d.]+) MiB',err)}
            if f'offloaded {layers}/33 layers to GPU' not in err or not all(buffers.get(k) for k in ('CUDA0','CPU_Mapped')):
                raise ValueError('wrong model placement')
            ex=dict(layers=layers,model_buffers_mib=buffers)
        out[name]=dict(**measured_intervals(events,io,probe,s['launch']),**ex,host_gib=host,peak=s['peak'],
                       limit_events=s['events']['max'],cgroup=s['cgroup'],scope=sha256_file(d/'scope.json'))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('quality','root','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();out=run(a)
    with a.output.open('x') as f:json.dump(out,f,sort_keys=True,allow_nan=False)
    for k,s in out.items():print(k,s['tokens'],round(s['launch_to_token_ns']/1e9,3),s['decode_read_bytes'],flush=True)
