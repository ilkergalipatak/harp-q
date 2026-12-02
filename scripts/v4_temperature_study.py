"""Prepare one split at a time on WSL. Replay the frozen fit and decision portably."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_ffn_floor import load,scope
from audit_live_funded import check
from audit_v4_reuse import ARM,RECEIPTS
from harpq.conditional_up import CAL_INPUT
from harpq.ffn_floor import recover
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.split_purchase import INPUT_C,SEAL_C
from harpq.v4_temperature import BETAS,UNIT,assess,choose,curves

QREC={'A':'6a7e961206246cd0f9cd45e4eab282b959f96877672f2904e1e3191460662c59','C':'e44b02709e18d6d39d5259471c4101992c4ba295e6dee29990ec0bee8069ef8d'}


def read(p):return json.loads(p.read_text())


def save(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')


def selection(e):
    with np.load(e/'fit.npz',allow_pickle=False) as f:
        check(f['rows'].tolist()==list(range(32)) and f['loss'].shape==(2,32,51),'invalid fit split')
        return dict(indices=[choose(v) for v in f['loss']],fit=sha256_file(e/'fit.npz'))


def prepare(a):
    d,panel,q,e,phase=a.d,a.panel,a.q,a.out,a.phase
    confirm=phase=='confirm';key='C' if confirm else 'A';sub='confirm' if confirm else 'screen'
    if phase!='fit':
        check(read(e/'frozen.json')==selection(e),'fit not frozen')
        if confirm:check(read(e/'check.json')['external_pass'],'A gate not met')
    seal=read(panel/'seal.json');inputs=INPUT_C if confirm else CAL_INPUT
    check(sha256_file(panel/'seal.json')==(SEAL_C if confirm else SEAL) and seal['inputs']==inputs,'wrong panel')
    ids=np.load(BytesIO(bound_bytes(panel/'targets.npy',seal['targets'],65536)),allow_pickle=False)
    check(ids.shape==(64,65) and ids.dtype==np.int64 and ids[:,:64].tobytes()==bound_bytes(panel/'inputs.i64',inputs,32768),'shifted histories')
    base=d/f'reuse-{sub}';p=d/f'temperature-{sub}'
    old=read(base/'result.json');new=read(p/'result.json');ref=read(q/'result.json')
    for o in (new,old,ref):scope(o)
    check(len({o['scope'] for o in (new,old,ref)})==3 and sha256_file(base/'result.json')==RECEIPTS[sub][1]
          and sha256_file(q/'result.json')==QREC[key] and new['inputs']==ref['inputs']==old['inputs']==inputs
          and all(new[k]==old[k] for k in ('pins','routes','witness','manifest','vbank','fit','book','maps','reference_bytes'))
          and sha256_file(p/'witness.npz')==new['witness'],'different graph or vocab control')
    h=load(p/(ARM+'.npz'),old['pins'][ARM],16<<20);qc=load(q/'q4.npz',ref['output'],16<<20)
    refs=[recover(z,ids) for z in (h,qc)]
    hp=p/'vocabulary.f32';files=[hp,q/'part0.f32',q/'part32.f32']
    pins=[new['raw_vocab'],*[v[1] for v in ref['parts']]]
    for path,n,pin in zip(files,(64,32,32),pins,strict=True):
        check(path.stat().st_size==n*64*32000*4 and sha256_file(path)==pin,'raw vocabulary not authenticated')
    mats=[np.memmap(path,dtype='<f4',mode='r',shape=(n,64,32000)) for path,n in zip(files,(64,32,32))]
    rows=list(range(64) if confirm else range(32) if phase=='fit' else range(32,64))
    loss=np.empty((2,len(rows),len(BETAS)),'f8');correct=np.empty((2,len(rows)),'i4');witness=[];label=None
    for m,small in enumerate((h,qc)):
        for j,row in enumerate(rows):
            z=mats[0][row] if m==0 else mats[1+row//32][row%32]
            target=ids[row,1:];v=z.astype('f8');mx=v.max(1)
            check(np.isfinite(z).all() and np.array_equal(z.argmax(1),small['top'][row])
                  and np.array_equal(z[np.arange(63),target[:63]],small['known'][row])
                  and np.array_equal(z[-1],small['last'][row]) and
                  np.allclose(mx+np.log(np.exp(v-mx[:,None]).sum(1)),small['lz'][row],rtol=0,atol=1e-10),'raw vs compact logits')
            loss[m,j],correct[m,j]=curves(z[16:],target[16:])
            check(abs(loss[m,j,UNIT]-refs[m][row,16:].mean())<1e-10,'identity temperature mismatch')
            if j==0:
                # One complete window per model/split supports an independent all-beta check.
                witness.append(z[16:].copy());label=target[16:].copy()
    out=e/(phase+'.npz')
    with out.open('xb') as f:np.savez_compressed(f,rows=rows,loss=loss,correct=correct,logits=witness,labels=label)
    save(e/(phase+'-source.json'),dict(raw=pins,new=sha256_file(p/'result.json'),old=RECEIPTS[sub][1],q=QREC[key],
                                       panel=inputs,arrays=sha256_file(out)))
    if phase=='fit':save(e/'frozen.json',selection(e))
    else:save(e/(phase+'.json'),replay(e,phase))


def replay(e,phase):
    fixed=selection(e);check(read(e/'frozen.json')==fixed,'changed frozen fit')
    for tag in ('fit',phase):
        src=read(e/(tag+'-source.json'));c=tag=='confirm';sub='confirm' if c else 'screen';key='C' if c else 'A'
        check(src['old']==RECEIPTS[sub][1] and src['q']==QREC[key] and src['panel']==(INPUT_C if c else CAL_INPUT)
              and sha256_file(e/(tag+'.npz'))==src['arrays'],'different scored source')
        with np.load(e/(tag+'.npz'),allow_pickle=False) as f:
            rows=f['rows'];loss=f['loss'];counts=f['correct'];labels=f['labels']
            check(rows.tolist()==list(range(64) if c else range(32) if tag=='fit' else range(32,64)) and
                  loss.shape==(2,len(rows),51) and counts.shape==(2,len(rows),) and labels.shape==(48,), 'wrong split geometry')
            for m,z in enumerate(f['logits']):
                x=z.astype('f8');x-=x[np.arange(48),labels,None]
                check(z.shape==(48,32000) and int((z.argmax(1)==labels).sum())==counts[m,0],'incorrect witness')
                # Different reduction from the production max/exp/sum kernel.
                for j in range(len(BETAS)):
                    ll=np.logaddexp.reduce(BETAS[j]*x,axis=1).mean()
                    check(abs(ll-loss[m,0,j])<1e-10,'independent vocabulary likelihood')
    return assess(loss[0],loss[1],tuple(fixed['indices']),counts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='mode',required=True)
    s=sp.add_parser('prepare')
    for k in ('d','panel','q','out'):s.add_argument(k,type=Path)
    s.add_argument('phase',choices=('fit','check','confirm'))
    s=sp.add_parser('replay');s.add_argument('out',type=Path);s.add_argument('phase',choices=('check','confirm'))
    a=p.parse_args()
    if a.mode=='prepare':prepare(a)
    else:print(json.dumps(replay(a.out,a.phase),indent=2,sort_keys=True,allow_nan=False))
