"""Pinned inputs and FP64 audit; confirmation is only accessible after the calibration gate."""
import numpy as np
from audit_compact_budget import bound,read,require,scored
from harpq.mistral_quality import RECEIPT_SHA,token_losses
from harpq.integrity import sha256_file
from harpq.read_budget_quality import paired_gate

PROTOCOL='863680cfd4b22429fb8715bc7e7a3fcbdb8bc19739e9af4bdf67a6ff79501065'
CAL='e98c37407c1b27a40133f53dcd8a8c74ffc58e69baf595b6f8b1416ad4aad576'


def inputs(root,phase):
    proto=read(bound(root/'inputs/protocol.json',PROTOCOL));h=proto['phases'][phase]['ids']
    ids=np.load(bound(root/'inputs'/(phase+'.npy'),h),allow_pickle=False)
    require(ids.shape==(32,65) and ids.dtype==np.int64 and 0<=ids.min()<=ids.max()<32000,'invalid ids')
    return h,ids


def study(root,phase,lib):
    d=root/phase;h,ids=inputs(root,phase);r=read(d/'report.json')
    require((r['phase'],r['inputs'],r['receipt'],r['lib'],r['calls'],r['device'])==
            (phase,h,RECEIPT_SHA,sha256_file(lib),224,'NVIDIA GeForce RTX 4090'),'wrong model or inputs')
    losses={};measures={}
    for arm in ('uniform','shift'):
        v=r['outputs'][arm]
        y=np.load(bound(d/(arm+'.npy'),v['logits']),allow_pickle=False,mmap_mode='r')
        require(y.shape==(32,64,32000),'incomplete scores')
        loss=token_losses(y,ids[:,1:])
        require(np.allclose(loss,scored(d/(arm+'-nll.npy'),v['nll'],(32,64)),rtol=1e-6,atol=2e-5),'GPU loss mismatch')
        losses[arm]=loss
        measures[arm]=dict(nll=float(loss.mean()),ppl=float(np.exp(loss.mean())),
                           thirds=[float(loss[:,a:b].mean()) for a,b in ((0,8),(8,56),(56,64))])
    g=paired_gate(losses['uniform'],losses['shift'])
    return dict(rows=measures,gate=g,sha=sha256_file(d/'report.json'))
