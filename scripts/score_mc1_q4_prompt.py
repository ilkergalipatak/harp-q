"""Eight existing causal prefixes, all natural physical arms vs matched-width llama.cpp Q4."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import numpy as np

from audit_mc1_quarter import GPU,archive,bit_ids,read,require,verify_admission
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mc1_q4_prompt import control,request
from harpq.micro_teacher import SENTINELS
from harpq.mistral_quality import token_losses
from harpq.physical_cohort import panel
from harpq.qconfirm import check_placement
from score_llama_control import GGUF

QUAL='a66b0808d2778da668fcc6bcb30b677baf3ee7db8260747458e8698777b49b36'
CASES=[(k,row) for k in ('wiki','play') for row in SENTINELS]
SIZE=8*16*32000*4


def data(confirm):
    a={k:panel(p/'panels/ids.npy',k) for k,p in [('wiki',confirm),('play',confirm/'second-source-score-v1')]}
    return np.stack([a[k][row,:17] for k,row in CASES])


def collect(work,confirm,exe,gguf):
    from harpq import mixtral_wsl as wsl
    require(sha256_file(gguf)==GGUF)
    rows=data(confirm);runs=[]
    with wsl.gpu_lock(GPU):
        wsl.verify_cuda_mask(GPU)
        for rev in (False,True):
            raw,err=(work/f'{int(rev)}.{s}' for s in ('f32','stderr'))
            ids=request(rows,rev);idle=wsl.check_idle(GPU)
            with raw.open('xb') as out,err.open('xb') as log:
                subprocess.run([exe,gguf,'33','quality16'],input=ids,stdout=out,stderr=log,check=True,timeout=240)
            check_placement({},33,err.read_text());require(raw.stat().st_size==SIZE)
            runs.append(dict(reverse=rev,idle=idle,raw=sha256_file(raw),stderr=sha256_file(err),inputs=sha256(ids).hexdigest()))
    with (work/'source.json').open('x') as f:
        json.dump(dict(gpu=GPU,gguf=GGUF,exe=sha256_file(exe),source=sha256_file(work/'source.tgz'),runs=runs),f,sort_keys=True)


def audit(work,qual,confirm,pin,exe,source):
    doc=read(work/'source.json',pin);q=read(qual/'verified.json',QUAL)
    require(q['scope_count']==48 and (doc['gpu'],doc['gguf'],doc['exe'],doc['source'])==(GPU,GGUF,exe,source))
    bound_bytes(work/'source.tgz',source,1<<20)
    tape=data(confirm);pred=[];require(len(doc['runs'])==2)
    for i,r in enumerate(doc['runs']):
        verify_admission(GPU,r['idle'])
        require(r['reverse'] is bool(i) and r['inputs']==sha256(request(tape,bool(i))).hexdigest())
        check_placement({},33,bound_bytes(work/f'{i}.stderr',r['stderr'],1<<20).decode())
        raw=bound_bytes(work/f'{i}.f32',r['raw'],SIZE);require(len(raw)==SIZE)
        pred.append(np.frombuffer(raw,dtype='<f4').reshape(8,16,32000))
    control(*pred);ref=token_losses(pred[0],tape[:,1:])
    receipt={k:h for h,k in (line.split() for line in bound_bytes(qual/'receipts.sha256',q['ledger'],64<<10).decode().splitlines())}
    rows={};summary={}
    for j,(k,row) in enumerate(CASES):
        v=rows[f'{k}-{row}']={'q4_nll':float(ref[j].mean())}
        for arm in ('dynamic','fixed'):
            t=f'g2-q{row:03}-{arm}-retain-physical-{k}';p=q['periods'][t]
            require(p['bits']==q['periods'][t.replace('g2','g4',1)]['bits'] and
                    sha256(tape[j,:16].astype('<u2').tobytes()).hexdigest()==p['prompt_sha'])
            rr=read(qual/t/'result.json',receipt[t+'/result.json'])
            x,c=archive(qual/t/'own.npz',rr['panels']['own']['archive'],15+len(p['tokens']))
            require(bit_ids(x,c)==p['bits'])
            loss=token_losses(x[None,:16],tape[j:j+1,1:])[0]
            v[arm]=dict(nll=float(loss.mean()),delta_q4=float((loss-ref[j]).mean()),
                        ordered_gate=p['passed'],top1_q4=int((x[:16].argmax(1)==pred[0][j].argmax(1)).sum()))
    for k in ('wiki','play'):
        vs=[rows[f'{k}-{row}'] for row in SENTINELS]
        summary[k]={a:dict(nats=float(np.mean([v[a]['delta_q4'] for v in vs])),
                           lower_loss_rows=sum(v[a]['delta_q4']<0 for v in vs),
                           relative_ppl_pct=float(100*np.expm1(np.mean([v[a]['delta_q4'] for v in vs])))) for a in ('fixed','dynamic')}
    return dict(raw_source=pin,exe=exe,worker=source,qualification=QUAL,rows=rows,summary=summary,
                occurrences=128,distinct_prompts=8,clock=False,inferential_gate=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);cmd=p.add_subparsers(dest='mode',required=True)
    for mode,keys in [('collect',('work','confirm','exe','gguf')),('audit',('work','qual','confirm','pin','exe','source'))]:
        s=cmd.add_parser(mode)
        for k in keys:s.add_argument(k,type=str if mode=='audit' and k in ('pin','exe','source') else Path)
    a=vars(p.parse_args())
    if a.pop('mode')=='collect':collect(**a)
    else:print(json.dumps(audit(**a),sort_keys=True,allow_nan=False))
