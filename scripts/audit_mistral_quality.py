"""Recompute teacher-forced NLL from frozen labels and complete FP32 logits without torch."""
import argparse
import json
from pathlib import Path

import numpy as np
from harpq.integrity import sha256_file
from harpq.mistral_quality import DATA_SHA, RECEIPT_SHA, token_losses


IDS_SHA='93d83e8011f2220de2562489adf81ab507bde3446bbbd2b720045768b5d1a677'


def audit(root):
    protocol=json.loads((root/'protocol/protocol.json').read_text())
    ids=root/'protocol/ids.npy'
    if (sha256_file(ids)!=IDS_SHA or protocol['ids_sha256']!=IDS_SHA or protocol['data_sha256']!=DATA_SHA
        or protocol['receipt_sha256']!=RECEIPT_SHA or protocol['corpus_tokens']!=292994
        or protocol['starts']!=[0,41837,83675,125513,167351,209189,251027,292865]):
        raise ValueError('changed evaluation sample')
    labels=np.load(ids,allow_pickle=False)[:,1:]
    rows={}
    for mode in ('original','w4','w6'):
        path=root/mode; r=json.loads((path/'report.json').read_text())
        if (r['mode']!=mode or r['calls']!=224 or r['receipt_sha256']!=RECEIPT_SHA or r['ids_sha256']!=IDS_SHA
            or not all(sha256_file(path/(key+'.npy'))==r[key+'_sha256'] for key in ('logits','nll'))):
            raise ValueError('wrong model evidence')
        logits=np.load(path/'logits.npy',mmap_mode='r',allow_pickle=False)
        if logits.shape!=(8,128,32000): raise ValueError('missing vocabulary or targets')
        loss=token_losses(logits,labels)
        gpu_loss=np.load(path/'nll.npy',allow_pickle=False)
        if gpu_loss.shape!=loss.shape or not np.allclose(gpu_loss,loss,atol=2e-5,rtol=2e-5):
            raise ValueError('GPU vs CPU loss mismatch')
        pred=logits.argmax(axis=-1)
        if mode=='original': ref=pred
        ppl=float(np.exp(np.mean(loss)))
        rows[mode]=dict(ppl=ppl,nll=float(loss.mean()), targets=loss.size,window_mean_nll=loss.mean(axis=1).tolist(),
             top1_correct=int((pred==labels).sum()),agree_with_original=int((pred==ref).sum()),
             logits_sha256=r['logits_sha256'],nll_sha256=r['nll_sha256'])
        rows[mode]['relative_ppl_pct']=100*(ppl/rows['original']['ppl']-1)
    return dict(rows=rows,protocol=protocol)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--output',type=Path);a=p.parse_args()
    data=json.dumps(audit(a.root),sort_keys=True,allow_nan=False)
    if a.output:
        with a.output.open('x') as f:f.write(data+'\n')
    print(data)
