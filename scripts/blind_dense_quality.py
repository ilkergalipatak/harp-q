"""Compare engines on the same sealed labels; independently replay the actual timed histories."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import re
import subprocess
import numpy as np
from audit_memory_envelope import bound,read
from budget_scope import save
from harpq.blind_dense import PROTOCOL,PROMPTS,teacher_sequences,quality_decision,run_name
from harpq.cross_engine import DRIVER
from harpq.integrity import sha256_file
from harpq.memory_envelope import replay_sequence
from harpq.mistral_quality import token_losses,RECEIPT_SHA
from harpq.repaired_envelope import PACKAGE,spans
from score_llama_control import GGUF
from score_upper_holdout import LIB

SCORER='5d74a75d52dbeea412d45f9c5c2660023cc32a31fea44fd9ba35fb57fc76dc7d'
LIB_LOCK='32f9dd33a9e0a0b5479dcb3854b7f85a6297f03b090922a1a27f9cc95acb2f99'


def inputs(a):
    t=read(bound(a.timing,a.sha));p=read(bound(a.inputs/'protocol.json',PROTOCOL))
    if (t['protocol'],t['prompts'],t['control'],t['gguf'])!=(PROTOCOL,PROMPTS,DRIVER,GGUF):
        raise ValueError('wrong timing provenance')
    prompts=np.load(bound(a.inputs/'prompts.npy',PROMPTS),allow_pickle=False)
    targets=np.load(bound(a.inputs/'targets.npy',p['targets']),allow_pickle=False)
    return t,prompts,targets,teacher_sequences(prompts,targets)


def linked(exe,lock):
    actual=subprocess.check_output(['ldd',str(exe)],text=True)
    seen={Path(p).resolve() for p in re.findall(r'(?:libllama|libggml[\w-]*)\.so => (\S+)',actual)}
    files={Path(bound(Path(p),h)).resolve() for h,p in (l.split() for l in bound(lock,LIB_LOCK).read_text().splitlines())}
    if seen!=files or len(files)!=5:raise ValueError('GGUF libraries differ from the timed configuration')


def score(a):
    import torch
    from mistral_mixed_inputs import device_settings
    from replay_read_limit import ScheduledDense
    from run_mistral_pilot import build
    from run_mistral_quality import OriginalWeights
    t,p,y,teach=inputs(a);a.out.mkdir(mode=0o700);files={}
    if torch.cuda.get_device_name()!='NVIDIA GeForce RTX 4090':raise ValueError('wrong GPU')
    device_settings();bound(a.library,LIB);bound(a.scorer,SCORER);bound(a.control,DRIVER)
    for exe in (a.scorer,a.control):linked(exe,a.lock)
    gguf=bound(a.gguf/'fixtures/q4.gguf',GGUF)
    def store(key,x):
        f=a.out/(key+'.npy');np.save(f,x,allow_pickle=False);files[key]=sha256_file(f)
    def batches(net,st,order,seqs,h=None):
        out={}
        for n in sorted({len(x) for x in seqs.values()}):
            keys=[i for i,x in seqs.items() if len(x)==n];st.names.clear()
            if h:st.dense_spans=spans(h,n)
            r=net(input_ids=torch.tensor([seqs[i] for i in keys],device='cuda'),use_cache=False)
            if (r.past_key_values is not None or st.names!=order or len(order)!=224
                    or r.logits.shape!=(len(keys),n,32000) or not r.logits.is_cuda):raise ValueError('incomplete independent model')
            z=r.logits.cpu().numpy()
            if z.dtype!=np.float32 or not np.isfinite(z).all():raise ValueError('invalid reference scores')
            out.update(zip(keys,z,strict=True))
        return out
    def own(i,h,k):
        return replay_sequence(p[i].tolist(),t['runs'][run_name(i,h,k)]['tokens'])
    with torch.inference_mode():
        root=a.harp/'fixtures/full';bound(root/'receipt.json',PACKAGE)
        net,st,order=build(root,True,None,a.library)
        for name in order:
            parent,key=name.rsplit('.',1);setattr(net.get_submodule(parent),key,ScheduledDense(name,st))
        for h in (2,4):
            seqs={f'teacher-{i}':z.tolist() for i,z in enumerate(teach)}
            for i in range(6):
                if not t['runs'][run_name(i,h,'serial')].get('failure'):seqs[f'own-{i}']=own(i,h,'serial')
            for k,z in batches(net,st,order,seqs,h).items():store(f'h{h}-{k}',z[15:] if k.startswith('teacher') else z)
        del net,st,order
        with ExitStack() as stack:
            bound(a.pilot/'full/receipt.json',RECEIPT_SHA)
            src=OriginalWeights(a.pilot/'assets',stack)
            net,st,order=build(a.pilot/'full',True,None,a.library,oracle_source=src);st.prefix=0
            for i,z in batches(net,st,order,dict(enumerate(teach.tolist()))).items():store(f'original-{i}',z[15:])
        del net,st,order
    # Conventional scorer consumes only actual previous IDs, never the label to score.
    for i in range(6):
        tasks={f'q4-teacher-{i}':teach[i].tolist()}
        for h in (2,4):
            if not t['runs'][run_name(i,h,'q4')].get('failure'):tasks[f'q4-h{h}-own-{i}']=own(i,h,'q4')
        for k,seq in tasks.items():
            f=a.out/(k+'.f32');err=a.out/(k+'.stderr');n=len(seq)-15
            with f.open('xb') as out,err.open('xb') as log:
                subprocess.run([str(a.scorer),str(gguf),'14','quality-stream32'],input=' '.join(map(str,[n,*seq])).encode(),
                               stdout=out,stderr=log,check=True)
            if (f.stat().st_size!=n*32000*4 or not all(s in err.read_text() for s in ('offloaded 14/33 layers to GPU',
                    'CPU_Mapped model buffer','CUDA0 model buffer','NVIDIA GeForce RTX 4090'))):raise ValueError('wrong hybrid scorer')
            files[k]=sha256_file(f);files[k+'.log']=sha256_file(err)
    save(a.out/'receipt.json',dict(timing=a.sha,library=LIB,scorer=SCORER,gguf=GGUF,original=RECEIPT_SHA,
         package=PACKAGE,protocol=PROTOCOL,lock=LIB_LOCK,files=files))


def audit(a):
    t,p,y,_=inputs(a);r=read(a.out/'receipt.json')
    if tuple(r[k] for k in ('timing','library','scorer','gguf','original','package','protocol','lock'))!=(
            a.sha,LIB,SCORER,GGUF,RECEIPT_SHA,PACKAGE,PROTOCOL,LIB_LOCK):raise ValueError('wrong quality run')
    def get(k,n):
        if k.startswith('q4-'):
            bound(a.out/(k+'.stderr'),r['files'][k+'.log'])
            z=np.fromfile(bound(a.out/(k+'.f32'),r['files'][k]),dtype='<f4').reshape(n,32000)
        else:z=np.load(bound(a.out/(k+'.npy'),r['files'][k]),allow_pickle=False)
        if z.shape!=(n,32000) or z.dtype!=np.float32 or not np.isfinite(z).all():raise ValueError('invalid score matrix')
        return z
    loss={}
    for k in ('h2-teacher','h4-teacher','q4-teacher','original'):
        z=np.stack([get(f'{k}-{i}',32) for i in range(6)])
        nll=token_losses(z,y);avg=float(nll.mean())
        loss[k]=dict(targets=nll.size,mean_nll=avg,ppl=float(np.exp(avg)),row_nll=nll.mean(1).tolist(),
                     correct=int((z.argmax(-1)==y).sum()))
    replay={};decision={}
    for h in (2,4):
        passed=True
        for i in range(6):
            for lane in ('serial','verify','q4'):
                key=run_name(i,h,lane);v=t['runs'][key]
                if v.get('failure'):passed=False;replay[key]=dict(missing=True);continue
                tokens=v['tokens'];n=len(tokens)
                if lane=='q4':
                    z=get(f'q4-h{h}-own-{i}',n);x=z.argmax(-1).tolist();equal=(x==tokens)
                    replay[key]=dict(own_argmax=sum(a==b for a,b in zip(x,tokens,strict=True)),count=n,equal=equal)
                else:
                    serial=t['runs'][run_name(i,h,'serial')]
                    if serial.get('failure') or tokens!=serial['tokens']:
                        replay[key]=dict(different_or_missing_history=True);passed=False;continue
                    z=get(f'h{h}-own-{i}',n+15)
                    native=np.load(bound(a.harp/key/'logits.npy',v['logits']),allow_pickle=False)
                    if native.shape!=z.shape or native.dtype!=np.float32 or not np.isfinite(native).all():
                        raise ValueError('wrong native scores')
                    count=int((z.argmax(-1)==native.argmax(-1)).sum())
                    close=bool(np.allclose(z,native,atol=.002,rtol=.002));equal=close and count==n+15
                    replay[key]=dict(argmax=count,count=n+15,allclose=close,max_abs=float(abs(z-native).max()),equal=equal)
                passed=passed and equal
        metrics=quality_decision(t['budgets'][str(h)],loss[f'h{h}-teacher']['mean_nll'],loss['q4-teacher']['mean_nll'])
        decision[str(h)]=dict(own_replay=passed,pareto=metrics if passed else None)
    return dict(timing=a.sha,receipt=sha256_file(a.out/'receipt.json'),loss=loss,replay=replay,decision=decision)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['score','audit'])
    for k in ('harp','gguf','inputs','timing','out','pilot','control','scorer','lock','library','report'):
        p.add_argument('--'+k,type=Path,required=k in ('harp','inputs','timing','out'))
    p.add_argument('--sha',required=True);a=p.parse_args()
    if a.mode=='score' and all((a.gguf,a.pilot,a.control,a.scorer,a.lock,a.library)):score(a)
    elif a.mode=='audit' and a.report:save(a.report,audit(a))
    else:p.error('missing mode-specific arguments')
