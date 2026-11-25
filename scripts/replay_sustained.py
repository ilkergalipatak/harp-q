"""Uncapped, untimed W6 native-independent dense reference for the actual generated trajectory."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from audit_compact_budget import bound,read,require
from audit_mistral_quality import IDS_SHA
from harpq.integrity import sha256_file
from harpq.memory_envelope import replay_sequence
from harpq.mistral_quality import RECEIPT_SHA
from mistral_mixed_inputs import device_settings
from run_mistral_pilot import build,save


def run(a):
    d=a.scope; s=read(d/'scope.json');r=read(d/'native.json')
    bound(d/'stdout',s['stdout']);bound(d/'logits.npy',r['logits'])
    ids=np.load(bound(a.ids,IDS_SHA),allow_pickle=False)[1,:16].tolist()
    require(r['receipt']==RECEIPT_SHA==sha256_file(a.full/'receipt.json') and s['sustained'] and
            s['rc']==0 and r['ids']==ids==s['ids'],'wrong source/native run')
    events=[list(map(int,v.split())) for v in (d/'stdout').read_text().splitlines()]
    require(events==r['events'],'native ledger differs from streamed token events')
    tokens=[row[1] for row in events];sequence=replay_sequence(ids,tokens)
    a.out.mkdir(mode=0o700)
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';device_settings()
    with torch.inference_mode():
        net,state,order=build(a.full,True,None,a.library)
        state.prefix=3
        # Full causal matrix in one call: no native cache, packet GEMV or incremental KV.
        result=net(input_ids=torch.tensor([sequence],device='cuda'),use_cache=False)
        y=result.logits[0]
        require(state.names==order and len(order)==224 and y.shape==(len(sequence),32000) and
                result.past_key_values is None and y.dtype==torch.float32,'incomplete dense oracle')
        np.save(a.out/'logits.npy',y.cpu().numpy(),allow_pickle=False)
    tok=AutoTokenizer.from_pretrained(a.full,local_files_only=True)
    other=read(a.control_scope/'scope.json')
    require(other['arm']=='q6' and other['rc']==0 and other['ids']==ids and other['sustained'],'wrong Q6 request')
    control=[int(line.split()[1]) for line in bound(a.control_scope/'stdout',other['stdout']).read_text().splitlines()]
    replay_sequence(ids,control)
    save(a.out/'report.json',dict(receipt=RECEIPT_SHA,library=sha256_file(a.library),scope=sha256_file(d/'scope.json'),
         ids=ids,sequence=sequence,generated=tokens,prompt=tok.decode(ids),continuation=tok.decode(tokens),
         control_generated=control,control_text=tok.decode(control),control_scope=sha256_file(a.control_scope/'scope.json'),
         logits=sha256_file(a.out/'logits.npy'),device=torch.cuda.get_device_name()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('full','ids','scope','control-scope','library','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
