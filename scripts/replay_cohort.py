"""Score each real Mistral trajectory alone in dense W6; never share an attention cache."""
import argparse
import os
from pathlib import Path
import numpy as np
import torch
from audit_compact_budget import bound,read,require
from audit_mistral_quality import IDS_SHA
from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA
from mistral_mixed_inputs import device_settings
from run_mistral_pilot import build,save


def run(a):
    u=read(a.scope/'cohort.json');s=read(a.scope/'scope.json')
    ids=np.load(bound(a.ids,IDS_SHA),allow_pickle=False)[:2,:16].tolist()
    require(u['width']==s['cohort_width']==2 and u['ids']==s['ids']==ids and s['rc']==0 and
            sha256_file(a.full/'receipt.json')==u['receipt']==RECEIPT_SHA,'wrong input')
    a.out.mkdir(mode=0o700)
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';device_settings()
    gold=[]
    with torch.inference_mode():
        net,state,order=build(a.full,True,None,a.library)
        state.prefix=3
        for prompt,tokens in zip(ids,u['outputs'],strict=True):
            require(len(tokens)==4,'missing generated trajectory')
            state.names.clear()
            seq=prompt+tokens[:-1]
            r=net(input_ids=torch.tensor([seq],device='cuda'),use_cache=False)
            y=r.logits[0]
            require(state.names==order and len(order)==224 and y.shape==(19,32000) and
                    r.past_key_values is None and y.dtype==torch.float32 and
                    y[15:].argmax(-1).tolist()==tokens,'independent dense trajectory mismatch')
            gold.append(y.cpu().numpy())
    np.save(a.out/'logits.npy',np.stack(gold),allow_pickle=False)
    save(a.out/'report.json',dict(ids=ids,tokens=u['outputs'],receipt=RECEIPT_SHA,device=torch.cuda.get_device_name(),
         scope=sha256_file(a.scope/'scope.json'),logits=sha256_file(a.out/'logits.npy'),library=sha256_file(a.library)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('scope','full','ids','library','out'):p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
