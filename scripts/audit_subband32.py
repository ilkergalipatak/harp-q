"""Portable held language, full-bank identity, and page prices for quarter-band purchases."""
import argparse,json
from io import BytesIO
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL,REPL_SEAL
from audit_ffn_floor import MANIFEST,read,scope,load
from audit_live_funded import check
from audit_w2_first import evaluate
from harpq.conditional_up import VBANK,CAL_INPUT
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import MAPS
from harpq.qconfirm import check_placement
from harpq.split_purchase import ARMS as COARSE,CONTROL,SEAL_C,choose
from harpq.subband32 import ARMS,BUNDLE,INPUT_D,SEAL_D,sub_bill
from harpq.v4_prefix import BOOK
from harpq.w4_activation import CATALOG,distinct_windows
from score_llama_control import GGUF

SPLIT='down60-twopass'
SUB='9abe9095959022b99678be921730eadb30166b50c0d153980db0602af9563d11'
PACK='7a810dec81b3dd1836046b8ae1b88cf102dcca5b012492b36d0b283a65ed928c'


def audit(d,prior,confirm=False,bank=False):
    p=d/'sub-pack';pack=read(p/'result.json',PACK);scope(pack);scopes={pack['scope']}
    cat=read(p/'catalog.json',SUB);check((pack['catalog'],cat['format'],cat['bank'],set(cat['layers']))==
        (SUB,'HQVS3201',VBANK,{str(k) for k in range(32)}),'wrong bank')
    for l,(chunk,index) in cat['layers'].items():
        f=p/f'L{int(l):02d}.index';check(len(bound_bytes(f,index,448*128))==448*128,'wrong index')
        if bank:
            f=f.with_suffix('.sub');check(f.stat().st_size==448*BUNDLE and sha256_file(f)==chunk,'corrupt small bank')
    out=dict(optional_files=32*448*BUNDLE,index_bytes=32*448*128,catalog_bytes=(p/'catalog.json').stat().st_size)
    def panel(path,h):
        meta=read(path/'seal.json',h);ids=np.load(BytesIO(bound_bytes(path/'targets.npy',meta['targets'],65536)),allow_pickle=False)
        check(ids.shape==(64,65) and ids.dtype==np.dtype('<i8') and
              bound_bytes(path/'inputs.i64',meta['inputs'],32768)==ids[:,:64].astype('<i8').tobytes(),'different histories')
        return meta,ids
    m,ids=panel(prior/'panel',SEAL);ref=json.loads((d/'split-screen/result.json').read_text());scope(ref);scopes.add(ref['scope'])
    def run(name,arms,ids,ip):
        p=d/name;r=json.loads((p/'result.json').read_text());scope(r)
        check(r['scope'] not in scopes and (r['fit'],r['manifest'],r['maps'],r['book'],r['vbank'],r['sub_bank'],r['inputs'])==
              (CATALOG,MANIFEST,MAPS,BOOK,VBANK,SUB,ip) and r['sub_bundle_bytes']==BUNDLE and r['sub_index_bytes']==448*128 and
              set(arms)==set(r['pins'])==set(r['routes']) and r['reference_bytes']==ref['reference_bytes'] and r['witness_arm']==arms[-1],
              'wrong small-worker graph')
        scopes.add(r['scope']);v={};wit=load(p/'witness.npz',r['witness'],8<<20)
        for k in arms:
            fine=k in ARMS;q,two=(ARMS if fine else COARSE)[k];groups=448 if fine else 112
            tr=r['routes'][k];check(set(tr)==set(NAMES) and all(b==('diag' if n.endswith('gate_proj') else
                list(q) if n.endswith('up_proj') else 'split-'+k) for n,b in tr.items()),'unexpected prefix')
            check((sub_bill(q) if fine else sum(q)*32*143360)==422051840,'different byte budget')
            for l in range(32):
                key=f'L{l:02d}_{k}_';ru,rd=[wit[key+kk] for kk in ('ru','rd')]
                check(all(v.dtype==('i2' if fine else 'u1') and np.array_equal(np.sort(v),np.arange(groups)) for v in (ru,rd)) and
                      (two or np.array_equal(ru,rd)),'bad per-role order')
            v[k]=evaluate(p,k,r['pins'][k],ids)[0]
        return r,v
    anchors=(CONTROL,SPLIT);r,ls=run('sub-screen',(*anchors,*ARMS),ids,CAL_INPUT)
    check(all(ref['pins'][k]==r['pins'][k] for k in anchors),'reassembled worker failed a coarse control')
    mean=lambda x:x[:,16:].mean(1);ppl=lambda x:float(np.exp(mean(x).mean()))
    choice=choose(mean(ls[SPLIT]),{k:mean(ls[k]) for k in ARMS})
    out.update(choice=choice,screen={k:dict(ppl=ppl(x),vs_split=contrast(x,ls[SPLIT])) for k,x in ls.items()})
    if not confirm:return out
    check(choice is not None,'no eligible calibration winner')
    z,di=panel(d/'panel-d',SEAL_D);check((z['after'],z['after_b'],z['after_c'],z['inputs'],z['seed'])==
        (SEAL,REPL_SEAL,SEAL_C,INPUT_D,620516) and len(z['starts'])==64 and min(np.diff(z['starts']))>=129,'different D')
    for pm,pi in [(m,ids),panel(prior/'replica/panel',REPL_SEAL),panel(d/'panel',SEAL_C)]:
        distinct_windows(di,pi);check(min(abs(i-j) for i in pm['starts'] for j in z['starts'])>=129,'overlap')
    _,v=run('sub-confirm',(*anchors,choice),di,INPUT_D);p=d/'sub-q4';q=json.loads((p/'result.json').read_text());scope(q)
    check(q['scope'] not in scopes and (q['inputs'],q['gguf'],q['tool'],len(q['parts']))==
          (INPUT_D,GGUF,'08d383e8edaf62ea6bdf18788f53301120a23b435e87443b74f632991df73fc3',2),'different external')
    for j,(wire,_,log) in zip((0,32),q['parts'],strict=True):
        check(sha256(' '.join(map(str,di[j:j+32,:64].ravel())).encode()).hexdigest()==wire,'external history mismatch')
        check_placement({},33,bound_bytes(p/f'part{j}.stderr',log,1<<20).decode())
    v['q4']=evaluate(p,'q4',q['output'],di)[0];deltas={k:contrast(v[choice],v[k]) for k in (*anchors,'q4')}
    s=deltas[SPLIT];out['confirm']=dict(ppl={k:ppl(x) for k,x in v.items()},deltas=deltas,internal=s['relative_ppl_pct']<=-.5 and
         max(s['half_ppl_pct'])<0 and max(s['upper95_nll'],deltas[CONTROL]['upper95_nll'])<0,external=deltas['q4']['upper95_pct']<=1)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('prior',type=Path)
    p.add_argument('--bank',action='store_true');p.add_argument('--confirm',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    raw=json.dumps(audit(a.root,a.prior,a.confirm,a.bank),indent=2,sort_keys=True,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
