"""Verify the five score files without torch, using architecture-derived byte counts."""
import argparse
import json
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_spec import names

MANIFEST='a1a345721964d54fface132e65e414224b8bc2cf2364a0a55b01e7d3ab9ddd44'
ARCHIVE='c159ef7df74ec8db5779350ec068570096dd95a7f7b2003e8f35ea8276c7dd86'
PANEL='8b24d039a9a6a473d0a0fc17f9111ea337e32d21525ba2d1d49357f38667fa95'


def check(v,why):
    if not v: raise ValueError(why)


def inventory(matrices,arm):
    check(set(matrices)==names(True)[0] and arm in ('1','2','3','4','mixed'),'matrix inventory')
    read=payload=weights=0
    for n,m in matrices.items():
        tag=n.split('.')[-1]
        rows={'k_proj':1024,'v_proj':1024,'up_proj':14336,'gate_proj':14336}.get(tag,4096)
        cols=14336 if tag=='down_proj' else 4096
        check(m['shape']==[rows,cols],'Mistral shape')
        depth=(3 if '.self_attn.' in n else 2) if arm=='mixed' else int(arm)
        weights+=rows*cols
        for i in range(4):
            data=rows*cols//4+(rows*cols//64 if i==0 else 0)
            # For these exact shapes each stripe's data is page-aligned; header costs one more page.
            check(data%(rows//128*4096)==0,'expected aligned Mistral bodies')
            extent=data+rows//128*4096
            check(extent==m['size'][i],'file accounting')
            if i<depth: read+=extent;payload+=data
    return dict(read=read,payload=payload,weights=weights)


def audit(a):
    meta=json.loads(bound_bytes(a.manifest,MANIFEST,1<<20))
    old=json.loads(bound_bytes(a.archive,ARCHIVE,1<<20))
    ref=np.asarray(old['arms']['q4_k_m']['windows'])
    result={}
    for arm in ('1','2','3','4','mixed'):
        path=a.run/(arm+'.json'); v=json.loads(path.read_bytes())
        check(v['panel']==PANEL and v['archive']==ARCHIVE and v['manifest']==MANIFEST and
              v['arm']==arm and v['calls']==224 and v['gpu']=='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8',
              'unmatched run')
        bill=inventory(meta['matrices'],arm);x=np.array(v['windows'])
        check(x.shape==ref.shape==(64,) and np.isfinite(x).all(),'window panel')
        check(np.allclose([x.mean(),np.exp(x.mean())],[v['nll'],v['ppl']],rtol=1e-12,atol=0),'NLL/PPL')
        check(v['file_read']==bill['read'] and v['packed_h2d']==bill['payload'] and
              v['static_rtn_full_matrix_hashes']==(224 if arm=='2' else 0),'model traffic/equality')
        shared=(2*32000*4096+65*4096)
        check(v['shared_checkpoint']==shared*2 and v['shared_device']==shared*4 and
              v['workspace_dense']==14336*4096*4,'nonpacket weights / workspace')
        # Recompute from paired windows; no runner decision code imported.
        d=x-ref; clusters=(d[::2]+d[1::2])/2
        rng=np.random.Generator(np.random.PCG64(620300))
        sims=rng.choice(clusters,(10000,32),replace=True).mean(1)
        upper=float(np.percentile(sims,95))
        gate=v['vs_q4_k_m']
        check(np.allclose([d.mean(),upper],[gate['delta_nll'],gate['upper95']],atol=1e-12,rtol=0)
              and gate['within_one_percent']==bool(upper<=np.log1p(.01)),'paired gate')
        result[arm]=dict(**bill,ppl=v['ppl'],delta_nll=float(d.mean()),upper95=upper,
                         passed=gate['within_one_percent'],source=sha256_file(path))
    return dict(manifest=MANIFEST,manifest_bytes=a.manifest.stat().st_size,reference_ppl=old['arms']['q4_k_m']['ppl'],
                arms=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('manifest','archive','run'): p.add_argument(k,type=Path)
    print(json.dumps(audit(p.parse_args()),sort_keys=True,allow_nan=False))
