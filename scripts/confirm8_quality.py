"""Untimed RTX controls: packed-dense equivalence, original on-policy history and conditional scores."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np

from audit_confirm8 import PANEL
from audit_memory_envelope import bound,read
from budget_scope import save
from harpq.confirmation import quality_row
from harpq.history_lookup import PANEL_ROWS
from harpq.integrity import sha256_file
from harpq.memory_envelope import replay_sequence
from harpq.mistral_quality import RECEIPT_SHA
from harpq.repaired_envelope import PACKAGE,UPPER_IDS
from history_verify32 import name
from score_upper_holdout import LIB


def inputs(a):
    exp=read(bound(a.measured,a.measured_sha))
    if exp['panel']!=PANEL or exp['rows']!=list(PANEL_ROWS):raise ValueError('wrong measured study')
    ids=np.load(bound(a.ids,UPPER_IDS),allow_pickle=False)
    bound(a.root/'fixtures/full/receipt.json',PACKAGE)
    prompts=[];w4=[];native=[]
    for row in PANEL_ROWS:
        label=name(row,'serial','A');u=exp['runs'][label];d=a.root/label
        receipt=read(bound(d/'native.json',u['native']))
        prompt=ids[row,:16].tolist();tokens=u['tokens']
        if receipt['ids']!=prompt or [e[1] for e in receipt['events']]!=tokens:raise ValueError('unbound history')
        replay_sequence(prompt,tokens)
        native.append(np.load(bound(d/'logits.npy',u['logits']),mmap_mode='r',allow_pickle=False))
        prompts.append(prompt);w4.append(tokens)
    return prompts,w4,native


def full_scores(net,state,order,prompts,outputs):
    """Full causal recomputation without KV; batch only equal lengths, never feed a future target."""
    import torch
    seqs=[replay_sequence(p,t) for p,t in zip(prompts,outputs,strict=True)]
    scores=[None]*len(seqs)
    for n in sorted({len(s) for s in seqs}):
        ii=[i for i,s in enumerate(seqs) if len(s)==n];state.names.clear()
        r=net(input_ids=torch.tensor([seqs[i] for i in ii],device='cuda'),use_cache=False)
        if (r.past_key_values is not None or len(order)!=224 or state.names!=order or
                r.logits.shape!=(len(ii),n,32000) or not r.logits.is_cuda):
            raise ValueError('incomplete independent dense traversal')
        raw=r.logits.cpu().numpy()
        if raw.dtype!=np.float32 or not np.isfinite(raw).all():raise ValueError('invalid dense scores')
        for j,i in enumerate(ii):scores[i]=raw[j].copy()
    return scores


def free_original(net,st,order,prompts):
    import torch
    from harpq.request_cohort import generate_cohort
    scores=[[] for _ in prompts];events=[[] for _ in prompts]
    def observe(phase,members,pos,logits,cache):
        kv=(*cache.key_cache,*cache.value_cache)
        if len(kv)!=64 or any(t.shape!=(len(members),8,pos,128) or t.device!=logits.device or
                               t.dtype!=torch.float32 for t in kv):raise ValueError('wrong original cache')
        if phase=='decode' or pos==16:
            x=logits[:,-1].cpu().numpy()
            for j,i in enumerate(members):scores[i].append(x[j].copy())
    tokens=generate_cohort(net,st,order,prompts,width=8,prompt_rows=8,new_tokens=32,limit=256,
               eos=2,emit=lambda i,t:events[i].append(t),observe=observe)
    if events!=tokens:raise ValueError('incomplete original generation')
    return tokens,[np.stack(x) for x in scores]


def score(a):
    import torch
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    from run_mistral_quality import OriginalWeights
    prompts,w4,_=inputs(a)
    bound(a.library,LIB);bound(a.pilot/'full/receipt.json',RECEIPT_SHA)
    if torch.cuda.get_device_name()!='NVIDIA GeForce RTX 4090':raise ValueError('wrong GPU')
    device_settings();a.out.mkdir(mode=0o700);files={}
    def store(key,arrays):
        files[key]={}
        for row,x in zip(PANEL_ROWS,arrays,strict=True):
            f=a.out/f'{key}-{row}.npy';np.save(f,x,allow_pickle=False);files[key][str(row)]=sha256_file(f)
    with torch.inference_mode():
        n,s,o=build(a.root/'fixtures/full',True,None,a.library);s.prefix=2
        store('dense',full_scores(n,s,o,prompts,w4));del n,s,o
        with ExitStack() as stack:
            source=OriginalWeights(a.pilot/'assets',stack)
            n,s,o=build(a.pilot/'full',True,None,a.library,oracle_source=source);s.prefix=0
            tokens,incremental=free_original(n,s,o,prompts);store('free',incremental)
            for key,history in [('on-free',tokens),('on-w4',w4)]:
                store(key,[x[15:] for x in full_scores(n,s,o,prompts,history)])
            dtypes=sorted(source.dtypes)
    save(a.out/'receipt.json',dict(measured=a.measured_sha,ids=UPPER_IDS,original=RECEIPT_SHA,packed=PACKAGE,
        library=LIB,files=files,free=dict(zip(map(str,PANEL_ROWS),tokens,strict=True)),source_dtypes=dtypes,
        device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda))


def audit(a):
    prompts,w4,native=inputs(a);r=read(a.out/'receipt.json')
    if ((r['ids'],r['measured'],r['original'],r['packed'],r['library'],r['device'])!=
            (UPPER_IDS,a.measured_sha,RECEIPT_SHA,PACKAGE,LIB,'NVIDIA GeForce RTX 4090') or
            not r['source_dtypes'] or not set(r['source_dtypes'])<={'torch.bfloat16','torch.float16'}):
        raise ValueError('different reference or measured input')
    out={}
    for i,row in enumerate(PANEL_ROWS):
        def get(key):
            return np.load(bound(a.out/f'{key}-{row}.npy',r['files'][key][str(row)]),allow_pickle=False)
        org=r['free'][str(row)]
        out[str(row)]=dict(quality_row(prompts[i],w4[i],org,native[i],get('dense'),get('on-w4'),get('free'),
                                     get('on-free')),original_tokens=org,w4_tokens=w4[i])
    return dict(measured=a.measured_sha,receipt=sha256_file(a.out/'receipt.json'),rows=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('score','audit'))
    for k in ('root','ids','measured','out','library','pilot','report'):
        p.add_argument('--'+k,type=Path,required=k not in ('library','pilot','report'))
    p.add_argument('--measured-sha',required=True)
    a=p.parse_args()
    if a.mode=='score' and a.library and a.pilot:score(a)
    elif a.mode=='audit' and a.report:save(a.report,audit(a))
    else:p.error('score requires --library and --pilot; audit requires --report')
