"""Reproduce held reconstruction and matched control language decisions without CUDA."""
import argparse,json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_ffn_floor import MANIFEST,load,read,scope
from audit_live_funded import check
from audit_w2_first import evaluate
from harpq.conditional_up import CAL_INPUT,REPL_INPUT,VBANK,SIZE,DEPTH,coverage_bill,open_book,language_decision,replica_decision
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import MAPS,PACKED
from harpq.mistral_mixed import TRAIN_SHA
from harpq.mistral_quality import token_losses
from harpq.v4_prefix import BOOK
from harpq.w4_activation import CATALOG,distinct_windows
from harpq.qconfirm import check_placement
from score_llama_control import GGUF

SEAL='39a368e904ff9a4bae61c935397b0921e10d7a1e5207ef647d9b53baaed75dd3'
FIT='521426b2b96ed30160f3c0c340304f4d71d137d67f017140423e0442f4ba6aa4'
REPL_SEAL='48d199313b1032124b72536b81c6e4c5fdbb3a0300757c5cb10d6fe2a0e5bba7'


def replica(d,coverage=False,full_raw=False):
    root=d/'replica';first=read(d/'panel/seal.json',SEAL);z=read(root/'panel/seal.json',REPL_SEAL)
    ids=np.load(BytesIO(bound_bytes(root/'panel/targets.npy',z['targets'],65536)),allow_pickle=False)
    prev=np.load(BytesIO(bound_bytes(d/'panel/targets.npy',first['targets'],65536)),allow_pickle=False)
    check((z['inputs'],z['after'],z['seed'],z['source'],z['excluded'])==
          (REPL_INPUT,SEAL,620514,TRAIN_SHA,first['excluded']+64) and ids.shape==(64,65) and
          ids[:,:64].astype('<i8').tobytes()==bound_bytes(root/'panel/inputs.i64',REPL_INPUT,32768)
          and len(z['starts'])==64 and min(np.diff(z['starts']))>=129 and
          min(abs(i-j) for i in z['starts'] for j in first['starts'])>=129,'replication panel overlap or identity')
    distinct_windows(prev,ids)
    scopes=set();loss={}
    for arm,key in [('scalar','wide30'),('v4','v4'),('q4','q4')]:
        p=root/arm;r=json.loads((p/'result.json').read_text());scope(r)
        check(r['scope'] not in scopes and r['inputs']==REPL_INPUT,'scoring identity');scopes.add(r['scope'])
        if arm=='q4':
            check((r['tool'],r['gguf'],len(r['parts']))==
                ('08d383e8edaf62ea6bdf18788f53301120a23b435e87443b74f632991df73fc3',GGUF,2),'wrong Q4 control')
            for j,(wire,raw,log) in zip((0,32),r['parts'],strict=True):
                check(sha256(' '.join(map(str,ids[j:j+32,:64].ravel())).encode()).hexdigest()==wire,'different Q4 history')
                check_placement({},33,bound_bytes(p/f'part{j}.stderr',log,1<<20).decode())
            pin=r['output']
        else:
            orig=json.loads((d/arm/'result.json').read_text());scope(orig)
            check(r['scope']!=orig['scope'] and (orig['inputs'],r['manifest'],r['fit'],r['maps'])==
                  (CAL_INPUT,MANIFEST,CATALOG,MAPS) and r['routes']==orig['routes'] and
                  r['reference_bytes']==orig['reference_bytes'] and set(r['pins'])=={key} and
                  (r['refit']==PACKED if arm=='scalar' else (r['vbank'],r['book'])==(VBANK,BOOK) and 'conditional' not in r),
                  'different replication model')
            pin=r['pins'][key]
        loss[arm]=evaluate(p,key,pin,ids)[0]
    if full_raw:
        old=read(root/'q4-rejected/result.json',sha256_file(root/'q4-rejected/result.json'))
        new=json.loads((root/'q4/result.json').read_text())
        check(old['host_peak']>4<<30 and old['scope']!=new['scope'] and old['output']==new['output'],'retry identity')
        for j,(first,last) in enumerate(zip(old['parts'],new['parts'],strict=True)):
            name=f'part{j*32}.f32';p=root/'q4'/name
            check(first[:2]==last[:2] and sha256_file(p)==last[1]==sha256_file(root/'q4-rejected'/name) and
                  p.stat().st_size==32*64*32000*4,'external raw identity')
            raw=np.memmap(p,dtype='<f4',mode='r',shape=(32,64,32000));sl=slice(32*j,32*(j+1))
            check(np.allclose(token_losses(raw,ids[sl,1:]),loss['q4'][sl],rtol=0,atol=1e-12),'raw external NLL')
    out=dict(**replica_decision(loss['scalar'],loss['v4'],loss['q4']),
                ppl={k:float(np.exp(x[:,16:].mean())) for k,x in loss.items()},windows=64,targets=3072)
    if not coverage:return out
    p=root/'coverage';r=json.loads((p/'result.json').read_text());scope(r);orig=json.loads((root/'v4/result.json').read_text())
    check(r['scope'] not in scopes and all(r[k]==orig[k] for k in ('vbank','maps','book','inputs','reference_bytes','fit','manifest')) and
          'conditional' not in r and r['final_witness_arm']=='deep112' and r['position']==[0,16] and set(r['pins'])==set(DEPTH),'wrong coverage graph')
    # 32 * (4096+14336+14336+4096) FP32s, 112 byte ranks/layer and NPZ headers.
    ws=load(p/'witness.npz',r['witness'],5<<20)
    shapes=dict(rank=(112,),x=(4096,),gate=(14336,),up=(14336,),down=(4096,))
    check(set(ws)=={f'L{l:02d}_{k}' for l in range(32) for k in shapes} and
          all(ws[f'L{l:02d}_{k}'].shape==sh and ws[f'L{l:02d}_{k}'].dtype==('u1' if k=='rank' else 'f4') and
              np.isfinite(ws[f'L{l:02d}_{k}']).all() for l in range(32) for k,sh in shapes.items()),'malformed last-arm witness')
    check(all(np.array_equal(np.sort(ws[f'L{l:02d}_rank']),np.arange(112)) for l in range(32)),'missing full-width group')
    out['coverage']={}
    for k,(w,h) in DEPTH.items():
        tr=r['routes'][k];check(set(tr)==set(NAMES) and all(v==('diag' if n.endswith('gate_proj') else
             [w,w,w,h] if n.endswith('up_proj') else 'paired-v4') for n,v in tr.items()),'changed depth')
        x=evaluate(p,k,r['pins'][k],ids)[0]
        if k=='v4':
            check(r['pins'][k]==orig['pins'][k] and np.array_equal(x,loss['v4']),'stock score not identical')
        out['coverage'][k]=dict(ppl=float(np.exp(x[:,16:].mean())),logical_optional_bytes=coverage_bill(w,h),
              vs_q4=contrast(x,loss['q4']),vs_width30=contrast(x,loss['v4']))
    return out


def audit(d):
    p=d/'panel';z=read(p/'seal.json',SEAL)
    ids=np.load(BytesIO(bound_bytes(p/'targets.npy',z['targets'],65536)),allow_pickle=False)
    raw=bound_bytes(p/'inputs.i64',CAL_INPUT,32768)
    check((z['inputs'],z['source'],z['seed'])==(CAL_INPUT,TRAIN_SHA,620513) and ids.shape==(64,65)
          and ids.dtype==np.dtype('<i8') and ids[:,:64].astype('<i8').tobytes()==raw
          and len(z['starts'])==64 and min(np.diff(z['starts']))>=129,'different label panel')
    fit=read(d/'fit/result.json',FIT);scope(fit);scopes={fit['scope']}
    open_book(bound_bytes(d/'fit/up.table',fit['conditional'],SIZE),fit['conditional'])
    num=32*28*128*4096//4
    check((fit['vbank'],fit['book'],fit['bytes'],fit['train_vectors'])==(VBANK,BOOK,SIZE,num) and
          0<fit['cells']<=65536 and set(fit['rows'])=={str(k) for k in range(32)},'geometry')
    es=[]
    for v in fit['rows'].values():
        x=np.array(v['sse']);check(v['vectors']==num//32 and x.shape==(2,) and (x>0).all() and np.isfinite(x).all(),'bad SSE')
        es.append(x)
    es=np.array(es);rec={};loss={};ppl={};witness={}
    for arm,key in [('scalar','wide30'),('v4','v4'),('conditional','v4')]:
        q=d/arm;r=json.loads((q/'result.json').read_text());scope(r)
        check(r['scope'] not in scopes and (r['inputs'],r['fit'],r['manifest'],r['maps'])==
              (CAL_INPUT,CATALOG,MANIFEST,MAPS) and set(r['pins'])=={key},'scorer ancestry')
        if arm=='scalar':check(r['refit']==PACKED,'scalar bank')
        elif arm=='conditional':check(r['conditional']==fit['conditional'] and r['conditional_file_bytes']==SIZE,'missing cost')
        else:check('conditional' not in r,'changed control')
        if arm!='scalar':
            check((r['vbank'],r['book'])==(VBANK,BOOK),'vector bank')
            wit=load(q/'witness.npz',r['witness'],16<<20)
            witness[arm]=[wit['L00_'+k] for k in ('x','gate','rank')]
        tr=r['routes'][key];check(set(tr)==set(NAMES) and all(v==('diag' if n.endswith('gate_proj') else
              [30,30,30,2] if n.endswith('up_proj') else 'paired-'+key) for n,v in tr.items()),'changed routing policy')
        scopes.add(r['scope']);rec[arm]=r
        loss[arm]=evaluate(q,key,r['pins'][key],ids)[0];ppl[arm]=float(np.exp(loss[arm][:,16:].mean()))
    check(rec['v4']['reference_bytes']==rec['conditional']['reference_bytes'] and all(np.array_equal(u,v)
          for u,v in zip(witness['v4'],witness['conditional'],strict=True)),'controls changed before first paid correction')
    return dict(ppl=ppl,**language_decision(loss['scalar'],loss['v4'],loss['conditional']),windows=64,targets=3072,
                fit_vectors=num,held_vectors=num,held_sse_ratio=float(es[:,1].sum()/es[:,0].sum()),
                layers_improved=int((es[:,1]<es[:,0]).sum()),occupied_cells=fit['cells'],additional_file_bytes=SIZE)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--out',type=Path)
    for flag in ('replica','coverage','raw'):p.add_argument('--'+flag,action='store_true')
    a=p.parse_args()
    val=replica(a.root,a.coverage,a.raw) if a.replica or a.coverage or a.raw else audit(a.root)
    raw=json.dumps(val,sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
