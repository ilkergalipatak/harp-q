"""CPU-only audit from stored FP32 logits; independently establish each phase decision."""
import argparse
import json
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file
from harpq.mistral_interactions import arms,select,gate,old_profile_ablation,decompose,require_calibration_pass
from harpq.mistral_quality import RECEIPT_SHA,token_losses

PROTOCOL='e096efaaeac2a09bcdc5e28c28aceff10fc8572af516fcd7005de9e6cab47d9b'
OLD_PLAN='b4ad4b6f214b82c10364f83577cdb054cd392731ea7baa64d0a45b35bb8c93d2'


def read(path):return json.loads(path.read_text())


def audit(root,prior,phase):
    if sha256_file(root/'inputs/protocol.json')!=PROTOCOL or sha256_file(prior/'plan.json')!=OLD_PLAN:
        raise ValueError('changed calibration plan or protocol')
    if phase=='confirm':require_calibration_pass(read(root/'gate.json'),sha256_file(root/'search.json'))
    protocol=read(root/'inputs/protocol.json')
    split='search' if phase=='diagnose' else phase
    file=root/'inputs'/(split+'.npy')
    if sha256_file(file)!=protocol['phases'][split]['ids_sha256']:raise ValueError('changed IDs')
    ids=np.load(file,allow_pickle=False)
    n={'search':8,'gate':16,'confirm':32}[split]
    if ids.shape!=(n,129) or ids.dtype!=np.int64:raise ValueError('wrong windows')
    result=dict(protocol=PROTOCOL,prior_plan=OLD_PLAN,phase=phase,rows={})
    modes=arms()
    if phase=='diagnose':modes=old_profile_ablation(read(prior/'plan.json')['blocks']['cal8'])
    elif phase!='search':
        s=read(root/'search.json');p=read(prior/'plan.json')['blocks']
        if phase=='gate' and s!=audit(root,prior,'search'):raise ValueError('changed search decision')
        modes={'joint':modes[s['selection']['joint']],'additive':modes[s['selection']['additive']],
               'w4':[],'w6':p['w6'],'stride':p['stride8'],'local':p['cal8']}
        result['search_sha256']=sha256_file(root/'search.json')
        if phase=='confirm':
            g=read(root/'gate.json')
            if not g['gate']['passed'] or g!=audit(root,prior,'gate'):
                raise ValueError('no accepted search candidate')
            result['gate_sha256']=sha256_file(root/'gate.json');modes['original']=None
    losses={}
    for k,blocks in modes.items():
        d=root/phase/k;r=read(d/'report.json');fn=d/'logits.npy'
        if (r['calls']!=224 or r['blocks']!=blocks or r['phase']!=phase or r['arm']!=k
                or r['receipt']!=RECEIPT_SHA or r['protocol']!=PROTOCOL or sha256_file(fn)!=r['logits']
                or sha256_file(d/'nll.npy')!=r['nll']):raise ValueError('wrong evidence: '+k)
        y=np.load(fn,mmap_mode='r',allow_pickle=False);cuda=np.load(d/'nll.npy',allow_pickle=False)
        if y.shape!=(n,128,32000) or cuda.shape!=(n,128):raise ValueError('wrong target coverage')
        loss=token_losses(y,ids[:,1:])
        if not np.allclose(cuda,loss,atol=2e-5,rtol=2e-5):raise ValueError('CPU/CUDA disagreement')
        losses[k]=loss
        result['rows'][k]=dict(ppl=float(np.exp(loss.mean())),mean_nll=float(loss.mean()),
                window_nll=loss.mean(axis=1).tolist(),targets=loss.size,blocks=blocks,
                correct=int((y.argmax(-1)==ids[:,1:]).sum()),report_sha256=sha256_file(d/'report.json'))
    if phase=='search':result['selection']=select(losses)
    elif phase=='diagnose':result['factorial']=decompose(losses)
    else:
        result['gate']=gate(*(losses[k] for k in ('joint','w4','stride','local')))
        result['joint_minus_additive']=float((losses['joint']-losses['additive']).mean())
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('search','gate','confirm','diagnose'))
    for n in ('root','prior','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();result=audit(a.root,a.prior,a.phase)
    with a.output.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
    print(a.phase, result.get('gate') or result.get('factorial') or
          (result['selection']['joint'],result['selection']['additive']),flush=True)
