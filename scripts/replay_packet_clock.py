"""Independent, untimed Mistral replay of every distinct validated sustained trajectory."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from audit_packet_clock import audit,read
from budget_scope import save
from embedding_row_pilot import WEIGHTS,require
from harpq.integrity import sha256_file
from packet_clock import check_builds,library


def layer_spans(layer,steps,length):
    require(type(layer) is int and 0<=layer<32,'invalid layer')
    at=0;spans=[]
    for s in steps:
        n=s['columns'];layers=s['w6_layers']
        require(type(n) is int and 0<n<=8 and all(type(i) is int and 0<=i<32 for i in layers)
                and layers==sorted(set(layers)),'invalid historical layer precision')
        p=3 if layer in layers else 2
        lo=spans.pop()[0] if spans and spans[-1][2]==p else at
        spans.append((lo,at+n,p));at+=n
    require(0<length==at,'incomplete score trajectory')
    return spans


def compare(gold,actual,prompt_len,tokens):
    require(prompt_len>0 and len(tokens)>0 and gold.shape==actual.shape==(prompt_len+len(tokens)-1,32000)
            and gold.dtype==actual.dtype==np.float32 and np.isfinite(gold).all() and np.isfinite(actual).all()
            and np.allclose(actual,gold,rtol=.002,atol=.002)
            and np.array_equal(gold.argmax(-1),actual.argmax(-1)) and gold[prompt_len-1:].argmax(-1).tolist()==tokens,
            'independent full-vocabulary or top-1 replay differs')
    return float(abs(actual-gold).max())


def replay(panel,report,study,out):
    require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
            text=True).strip(),'GPU already in use; no parallel benchmark')
    check_builds(study);evidence=read(report);pin=sha256_file(report)
    require(json.loads(json.dumps(audit(panel)))==evidence,'frozen audit differs from raw evidence')
    out.mkdir(mode=0o700)
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    from mistral_mixed_inputs import device_settings
    from replay_read_limit import ScheduledDense
    from run_mistral_pilot import build
    device_settings()
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong oracle device')
    answer=[]
    class Layer(ScheduledDense):
        def forward(self,x):
            self.state.dense_spans=schedule[int(self.name.split('.')[2])]
            return super().forward(x)
    with torch.inference_mode():
        net,state,order=build(WEIGHTS,True,None,library(study,'generic'))
        for name in order:
            parent,key=name.rsplit('.',1);setattr(net.get_submodule(parent),key,Layer(name,state))
        for i,run in enumerate(evidence['runs']):
            p,h,rep,arm=run['case']
            if rep!=0 or arm!='generic':continue
            d=panel/f'case-{i:02d}';m=read(d/'model.json')
            require(sha256_file(d/'model.json')==run['model'] and sha256_file(d/'scores.npy')==run['scores'],
                    'native trajectory changed')
            prompt=evidence['prompt_ids'][p];tokens=run['tokens'];ids=prompt+tokens[:-1]
            schedule=[layer_spans(layer,m['result']['read_steps'],len(ids)) for layer in range(32)]
            state.names.clear()
            y=net(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
            require(y.past_key_values is None and state.names==order and len(order)==224,'incomplete dense path')
            gold=y.logits[0].cpu().numpy()
            err=compare(gold,np.load(d/'scores.npy',allow_pickle=False),len(prompt),tokens)
            f=out/f'p{p}-h{h}.npy'
            with f.open('xb') as dst:np.save(dst,gold,allow_pickle=False)
            answer.append(dict(prompt=p,host=h,positions=len(ids),tokens=len(tokens),max_abs=err,
                               gold=sha256_file(f),native=run['scores']))
    require(len(answer)==4 and sha256_file(report)==pin,'incomplete oracle or changed parent report')
    save(out/'summary.json',dict(audit=pin,replays=answer))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('panel','audit','matched_study','new_output'):p.add_argument(k,type=Path)
    a=p.parse_args();replay(a.panel,a.audit,a.matched_study,a.new_output)
