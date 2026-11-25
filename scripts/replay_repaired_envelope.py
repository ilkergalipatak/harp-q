"""Independent, no-KV dense replay for a quality history or an actual timed trajectory."""
import argparse
from pathlib import Path

import numpy as np
import torch
from audit_compact_budget import bound,read,require
from harpq.integrity import sha256_file
from harpq.memory_envelope import replay_sequence
from harpq.repaired_envelope import PACKAGE,UPPER_IDS,spans
from mistral_mixed_inputs import device_settings
from replay_read_limit import ScheduledDense
from run_mistral_pilot import build,save
from score_upper_holdout import LIB


@torch.inference_mode()
def run(a):
    root=a.root/'fixtures/full';bound(root/'receipt.json',PACKAGE);bound(a.library,LIB)
    ids=np.load(bound(a.ids,UPPER_IDS),allow_pickle=False);device_settings()
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090' and ids.shape==(64,65),'wrong source')
    a.out.mkdir(mode=0o700)
    net,st,order=build(root,True,None,a.library)
    for n in order:
        parent,key=n.rsplit('.',1);setattr(net.get_submodule(parent),key,ScheduledDense(n,st))
    reports={}
    long=a.mode=='opening32'
    for host in ((2,) if long else ((4,) if a.mode=='quality' else (2,4))):
        if a.mode=='quality':x=ids[:,:64].copy()
        else:
            d=a.root/('long-fast2A' if long else f'harp{host}A');r=read(d/'native.json');t=[e[1] for e in r['events']]
            require(r['ids']==ids[0,:16].tolist() and (long or len(t)==4) and 2 not in t[:-1],'wrong prompt or early EOS')
            x=np.array([replay_sequence(r['ids'],t) if long else r['ids']+t[:-1]],dtype='i8')
        st.names.clear();st.dense_spans=spans(host,x.shape[1])
        y=net(input_ids=torch.from_numpy(x).cuda(),use_cache=False)
        require(y.past_key_values is None and st.names==order and len(order)==224,'wrong dense traversal')
        raw=y.logits.cpu().numpy()
        require(raw.shape==(*x.shape,32000) and raw.dtype==np.float32 and np.isfinite(raw).all(),'wrong logits')
        f=a.out/f'host{host}.npy';np.save(f,raw,allow_pickle=False)
        s=dict(spans=st.dense_spans,logits=sha256_file(f))
        if a.mode=='quality':
            g=torch.nn.functional.cross_entropy(y.logits.flatten(0,1),torch.tensor(ids[:,1:].reshape(-1),device='cuda'),
                                                reduction='none').reshape(64,64).cpu().numpy()
            f=a.out/'nll.npy';np.save(f,g,allow_pickle=False);s['nll']=sha256_file(f)
        else:
            for rep in (('fast2A','demand2A','demand2B','fast2B') if long else ('A','B')):
                d=a.root/('long-'+rep if long else f'harp{host}{rep}');r=read(d/'native.json')
                z=np.load(bound(d/'logits.npy',r['logits']),allow_pickle=False)
                require(z.shape==raw[0].shape and np.allclose(z,raw[0],atol=.002,rtol=.002)
                        and np.array_equal(z.argmax(-1),raw[0].argmax(-1)) and raw[0,15:].argmax(-1).tolist()==t
                        and [e[1] for e in r['events']]==t,'greedy or dense replay mismatch')
                s[rep]=dict(max_abs=float(abs(z-raw[0]).max()),source=sha256_file(d/'native.json'))
        reports[str(host)]=s
    save(a.out/'report.json',dict(mode=a.mode,reports=reports,library=LIB,package=PACKAGE,ids=UPPER_IDS))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('quality','greedy','opening32'))
    for k in ('root','ids','library','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
