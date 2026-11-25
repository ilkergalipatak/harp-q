"""Independent uncapped position-wise W4/W6 reference for the four-GiB row panel."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from embedding_row_pilot import IDS,LIB,WEIGHTS,require,save
from harpq.integrity import sha256_file
from harpq.repaired_envelope import PACKAGE,UPPER_IDS,spans
from joint_row_audit import compare_dense
from mistral_mixed_inputs import device_settings
from replay_read_limit import ScheduledDense
from run_mistral_pilot import build


@torch.inference_mode()
def replay(panel):
    report=panel/'audit.json';summary=json.loads(report.read_bytes())['4']
    require(sha256_file(IDS)==UPPER_IDS and sha256_file(WEIGHTS/'receipt.json')==PACKAGE and
            sha256_file(LIB)=='472a8840360225dbacfe3879aba54f70c174a47db15ac210db06dff2c451582d','wrong inputs')
    device_settings()
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong replay device')
    tokens=summary['reinvest']['tokens'];ids=np.load(IDS,allow_pickle=False)[31,:16].tolist()
    net,state,order=build(WEIGHTS,True,None,LIB)
    for name in order:
        parent,key=name.rsplit('.',1);setattr(net.get_submodule(parent),key,ScheduledDense(name,state))
    state.dense_spans=spans(4,19)
    y=net(input_ids=torch.tensor([ids+tokens[:-1]],device='cuda'),use_cache=False)
    require(y.past_key_values is None and state.names==order and len(order)==224,'wrong independent model')
    gold=y.logits[0].cpu().numpy()
    errors={}
    for lane in ('resident','reinvest'):
        f=panel/f'h4-{lane}'/'scores.npy'
        require(sha256_file(f)==summary[lane]['scores'],'scores differ from paired run')
        errors[lane]=compare_dense(np.load(f,allow_pickle=False),gold,summary[lane]['tokens'])
    with (panel/'gold4.npy').open('xb') as f:np.save(f,gold,allow_pickle=False)
    save(panel/'gold4.json',dict(dense=sha256_file(panel/'gold4.npy'),audit=sha256_file(report),
         max_abs=errors,tokens=tokens,spans=state.dense_spans,ids=UPPER_IDS,package=PACKAGE))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('panel',type=Path)
    replay(p.parse_args().panel)
