"""Uncapped FP32 original-checkpoint scoring of both streamed histories, separate from latency."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from audit_compact_budget import bound,read,require
from harpq.generation_quality import conditional_choices
from harpq.integrity import sha256_file
from harpq.memory_envelope import replay_sequence
from harpq.mistral_quality import RECEIPT_SHA
from harpq.repaired_envelope import UPPER_IDS,auth32_name
from run_mistral_pilot import save


def inputs(a):
    from audit_sustained_auth import SHORT,DENSE_LIB
    exp=read(a.experiment);bound(a.library,DENSE_LIB)
    require(exp['prior']==SHORT and len(exp['rows'])==12,'wrong sustained experiment')
    ids=np.load(bound(a.ids,UPPER_IDS),allow_pickle=False)
    for row in (7,31):
        label=auth32_name(row,'helper','A');record=exp['rows'][label]
        path=a.root/label
        native=read(bound(path/'native.json',record['native']))
        prompt=ids[row,:16].tolist();tokens=record['tokens'];sequence=replay_sequence(prompt,tokens)
        q=np.load(bound(path/'logits.npy',record['logits']),allow_pickle=False)
        require(native['ids']==prompt and tokens==[e[1] for e in native['events']] and
                q.shape==(len(sequence),32000),'wrong prompt or quantized history')
        yield row,sequence,tokens,q[15:]


def score(a):
    import torch
    from mistral_mixed_inputs import device_settings
    from run_mistral_quality import OriginalWeights
    from run_mistral_pilot import build
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong device')
    device_settings();bound(a.pilot/'full/receipt.json',RECEIPT_SHA)
    a.out.mkdir(mode=0o700)
    with ExitStack() as stack,torch.inference_mode():
        source=OriginalWeights(a.pilot/'assets',stack)
        net,state,order=build(a.pilot/'full',True,None,a.library,oracle_source=source);state.prefix=0
        hashes={}
        for row,seq,_,_ in inputs(a):
            state.names.clear()
            result=net(input_ids=torch.tensor([seq],device='cuda'),use_cache=False)
            raw=result.logits[0,15:].cpu().numpy().copy()
            require(result.past_key_values is None and state.names==order and len(order)==224 and
                    raw.shape==(len(seq)-15,32000) and raw.dtype==np.float32 and np.isfinite(raw).all(),
                    'wrong checkpoint traversal or scores')
            path=a.out/f'original-{row}.npy';np.save(path,raw,allow_pickle=False);hashes[str(row)]=sha256_file(path)
    save(a.out/'checkpoint.json',dict(model=RECEIPT_SHA,experiment=sha256_file(a.experiment),files=hashes,
                                    source_dtypes=sorted(source.dtypes)))


def audit(a):
    receipt=read(a.out/'checkpoint.json')
    require(receipt['model']==RECEIPT_SHA and receipt['experiment']==sha256_file(a.experiment)
            and set(receipt['files'])=={'7','31'} and receipt['source_dtypes'] and
            set(receipt['source_dtypes'])<={'torch.bfloat16','torch.float16'},'wrong original checkpoint')
    out={}
    for row,_,tokens,q in inputs(a):
        original=np.load(bound(a.out/f'original-{row}.npy',receipt['files'][str(row)]),allow_pickle=False)
        out[str(row)]=dict(tokens=tokens,**conditional_choices(q,original,tokens))
    save(a.report,dict(reference='original-source-promoted-fp32-no-kv',history='native-greedy',rows=out,
                       checkpoint=sha256_file(a.out/'checkpoint.json'),experiment=receipt['experiment']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('score','audit'))
    for k in ('root','experiment','ids','library','out','pilot','report'):
        p.add_argument('--'+k,type=Path,required=k not in ('pilot','report'))
    a=p.parse_args()
    if a.mode=='score' and a.pilot:score(a)
    elif a.mode=='audit' and a.report:audit(a)
    else:p.error('score needs --pilot; audit needs --report')
