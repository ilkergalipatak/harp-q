"""Matched-width Q4 scores, independently audited physical I/O and locked paired inference."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from audit_mc1_deployment32 import NAMES,cases,index,observe,panel_inputs,parent,sentinel
from audit_mc1_quarter import GPU,read,require,verify_admission
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mc1_deployment32 import ROWS,decision,groups
from harpq.mc1_q4_prompt import control,request
from harpq.mistral_quality import token_losses
from harpq.qconfirm import check_placement
from score_llama_control import GGUF

WORKER='a7b3f5c4c2fed85d39387c680e70ca885cadb628f2ad030a031367aa01139dd6'
SHORT='4c38a7e14105c3222409feb3afc92d7abf019cf87596a0d10d9c5111c34a0fda'
CHECK='e0e0eed2be863248f6994f3743b7105957696716ad3f9cfb052ac92ec062619e'
EXE='fff3e6148f99a80af2d19b1200edd69c2509196723e19fef909ab64b56d73e2c'
SIZE=8*16*32000*4


def batch(inputs,items):
    return np.stack([inputs[k][row,:17] for k,row in items])


def collect(dst,confirm,exe,gguf):
    from harpq import mixtral_wsl as wsl
    require(sha256_file(gguf)==GGUF and sha256_file(exe)==EXE)
    inputs=panel_inputs(confirm);runs=[]
    with wsl.gpu_lock(GPU):
        wsl.verify_cuda_mask(GPU)
        for rev,j,items in groups():
            tag=f'b{j}-r{int(rev)}';raw,err=(dst/f'{tag}.{s}' for s in ('f32','stderr'))
            ids=request(batch(inputs,items),False);idle=wsl.check_idle(GPU)
            with raw.open('xb') as out,err.open('xb') as log:
                subprocess.run([exe,gguf,'33','quality16'],input=ids,stdout=out,stderr=log,check=True,timeout=240)
            check_placement({},33,err.read_text());require(raw.stat().st_size==SIZE)
            runs.append(dict(tag=tag,raw=sha256_file(raw),log=sha256_file(err),input=sha256(ids).hexdigest(),idle=idle))
    with (dst/'source.json').open('x') as f:
        json.dump(dict(gpu=GPU,gguf=GGUF,exe=EXE,source=sha256_file(dst/'scorer.tgz'),runs=runs),f,sort_keys=True)


def external(dst,inputs,pin,srcpin):
    doc=read(dst/'source.json',pin);bound_bytes(dst/'scorer.tgz',srcpin,1<<20)
    require((doc['gpu'],doc['gguf'],doc['exe'],doc['source'])==(GPU,GGUF,EXE,srcpin))
    files={}
    for (rev,j,items),r in zip(groups(),doc['runs'],strict=True):
        tag=f'b{j}-r{int(rev)}';require(r['tag']==tag and r['input']==sha256(request(batch(inputs,items),False)).hexdigest())
        verify_admission(GPU,r['idle'])
        check_placement({},33,bound_bytes(dst/f'{tag}.stderr',r['log'],1<<20).decode())
        files[j,rev]=dst/f'{tag}.f32',r['raw']
    scored={}
    for rev,j,items in groups()[:8]:
        arrays=[]
        for v in (False,True):
            path,h=files[j,v];payload=bound_bytes(path,h,SIZE);require(len(payload)==SIZE)
            arrays.append(np.frombuffer(payload,dtype='<f4').reshape(8,16,32000))
        control(*arrays)
        losses=token_losses(arrays[0],batch(inputs,items)[:,1:])
        for z,item in enumerate(items):scored[item]=losses[z],arrays[0][z].argmax(1)
    require(len(scored)==64);return scored


def audit(work,qual,midroot,confirm,pin,qpin,srcpin):
    s=sentinel(work,qual,midroot,confirm,SHORT)
    require(s==read(work/'sentinel.json',CHECK) and s['worker']==WORKER)
    pins=index(work/'panel.sha256',pin);roster=cases('panel')
    require(set(pins)=={'worker.tgz','sentinel.json','sentinel.sha256'}|{f'{t}/{k}.json' for t,_,_ in roster for k in NAMES}
            and (pins['worker.tgz'],pins['sentinel.json'],pins['sentinel.sha256'])==(WORKER,CHECK,SHORT))
    inputs=panel_inputs(confirm);ref=external(work/'q4',inputs,qpin,srcpin)
    _,base,end,all_miss=parent(qual,midroot);seen={s['scope'],end['scope']};last=s['end'];periods={}
    for tag,key,row in roster:
        ids=inputs[key][row,:17];prompt=ids[:16].tolist()
        rec,_,x,_=observe(work,tag,pins,prompt,base,all_miss,last,seen)
        seen.add(rec['scope']);last=rec['end']
        loss=token_losses(x[None],ids[None,1:])[0];q,preds=ref[key,row]
        periods[tag]=dict(**rec,nll=float(loss.mean()),q4_nll=float(q.mean()),delta=float((loss-q).mean()),
                          top1_agree=int((x.argmax(1)==preds).sum()),position_deltas=(loss-q).tolist())
    summary={k:decision([periods[f'g2-d{r:03}-{k}']['delta'] for r in ROWS]) for k in ('wiki','play')}
    return dict(worker=WORKER,scorer=srcpin,q4_source=qpin,physical_ledger=pin,sentinel=CHECK,
                rows_per_source=32,targets=1024,summary=summary,periods=periods,
                advance=all(v['pass'] for v in summary.values()),timing=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='cmd',required=True)
    for cmd,keys in [('collect',('dst','confirm','exe','gguf')),('audit',('work','qual','midroot','confirm','pin','qpin','srcpin'))]:
        s=subs.add_parser(cmd)
        for k in keys:s.add_argument(k,type=str if k in ('pin','qpin','srcpin') else Path)
    a=vars(p.parse_args())
    if a.pop('cmd')=='collect':collect(**a)
    else:print(json.dumps(audit(**a),sort_keys=True,allow_nan=False))
