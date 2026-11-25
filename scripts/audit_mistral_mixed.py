"""Independently score the frozen mixed experiment from raw logits (NumPy only)."""
import argparse
import json
from pathlib import Path
import numpy as np

from harpq.integrity import sha256_file
from harpq.mistral_mixed import MODES, choose_blocks, paired_quality
from harpq.mistral_quality import RECEIPT_SHA, token_losses

PROTOCOL='02f6f11509e7fe9855d9a772e2218862e9823e4f03ffa2ad1af6581ed52e94f0'
PLAN='b4ad4b6f214b82c10364f83577cdb054cd392731ea7baa64d0a45b35bb8c93d2'
TEST_IDS='3a3d7fb20d02f6739d14eeda001dbb032c41bd4ef13cf375d1b9b1927541b7c9'


def read(path):return json.loads(path.read_text())


def audit(root,native):
    if (sha256_file(root/'inputs/protocol.json')!=PROTOCOL or sha256_file(root/'plan.json')!=PLAN
            or sha256_file(root/'inputs/test.npy')!=TEST_IDS):raise ValueError('changed frozen experiment')
    plan=read(root/'plan.json'); modes=plan['blocks']; cost=plan['stage_cost_per_block']
    expected=dict(w4=[],w6=list(range(32)),stride8=list(range(0,32,4)),stride16=list(range(0,32,2)))
    for k in (8,16):expected['cal'+str(k)]=choose_blocks(plan['w4']['local'],plan['w6']['local'],k)
    if (modes!=expected or cost!=[368,57941184,59310080] or plan['receipt_sha256']!=RECEIPT_SHA
            or plan['protocol_sha256']!=PROTOCOL):raise ValueError('wrong calibration selection or cost')
    ids=np.load(root/'inputs/test.npy',allow_pickle=False);rows={};links={}
    for arm in ('original',*MODES):
        path=root/arm;r=read(path/'report.json')
        if (r['arm']!=arm or r['calls']!=224 or r['receipt_sha256']!=RECEIPT_SHA or r['plan_sha256']!=PLAN
                or r['blocks']!=modes.get(arm) or r['ids_sha256']!=TEST_IDS or
                any(sha256_file(path/(n+'.npy'))!=r[n+'_sha256'] for n in ('nll','logits'))):
            raise ValueError('wrong evidence: '+arm)
        logits=np.load(path/'logits.npy',mmap_mode='r',allow_pickle=False)
        if logits.shape!=(32,128,32000):raise ValueError('wrong test coverage')
        loss=token_losses(logits,ids[:,1:]);gpu=np.load(path/'nll.npy',allow_pickle=False)
        if gpu.shape!=loss.shape or not np.allclose(gpu,loss,atol=2e-5,rtol=2e-5):
            raise ValueError('CPU/GPU NLL mismatch: '+arm)
        preds=logits.argmax(axis=-1)
        if arm=='original':original=preds
        rows[arm]=dict(ppl=float(np.exp(loss.mean())),mean_nll=float(loss.mean()),
            window_nll=loss.mean(axis=1).tolist(),top1_correct=int((preds==ids[:,1:]).sum()),
            agree_with_original=int((preds==original).sum()),targets=loss.size,
            cold_aligned_bytes=None if arm=='original' else (64+len(modes[arm]))*cost[2])
        if native and arm in ('cal8','cal16'):
            npth=root/('native-'+arm);nr=read(npth/'report.json')
            values=np.load(npth/'logits.npy',allow_pickle=False);gold=logits[[0,31],:4]
            if (nr['plan_sha256']!=PLAN or nr['arm']!=arm or nr['blocks']!=modes[arm] or
                    sha256_file(npth/'logits.npy')!=nr['logits_sha256'] or
                    values.dtype!=np.float32 or values.shape!=gold.shape or
                    not np.isfinite(values).all() or not np.array_equal(gold.argmax(-1),values.argmax(-1)) or
                    not np.allclose(values,gold,atol=.002,rtol=.002) or len(nr['steps'])!=8):
                raise ValueError('wrong native result')
            for t,c in enumerate(nr['steps']):
                n=64+len(modes[arm]);w=int(t>0)
                if ((c['requests'],c['chunks'],c['ssd_physical'],c['weight_h2d'],c['ssd_logical'],
                     c['gpu_hits'],c['ram_hits'],c['status_d2h'],c['gpu_evictions'],c['ram_evictions'])
                       !=(cost[0]*n,cost[0]*n,cost[2]*n-w*503316480,cost[1]*n-w*267407360,
                          cost[1]*n-w*499163136,1024*w,1024*w,4*(224+cost[0]*n),0,0)):
                    raise ValueError('mixed native accounting')
            diff=float(np.abs(values-gold).max())
            if diff!=nr['max_abs']:raise ValueError('wrong native error')
            links[arm]=dict(max_abs=diff,cold=nr['steps'][0],warm=nr['steps'][-1])
    paired={k:paired_quality(rows['cal'+k]['window_nll'],rows['stride'+k]['window_nll'],rows['w4']['window_nll'])
            for k in ('8','16')}
    return dict(rows=rows,paired=paired,links=links,blocks=modes,plan_sha256=PLAN,protocol_sha256=PROTOCOL)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--native',action='store_true');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=audit(a.root,a.native)
    with a.output.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
    print({k:round(v['ppl'],4) for k,v in result['rows'].items()},flush=True)
