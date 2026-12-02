"""Audit the new full bank and cheap-router language result against frozen controls."""
import argparse,json
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_ffn_floor import MANIFEST,load,read,scope
from audit_live_funded import check
from audit_w2_first import evaluate
from harpq.channel_bands import LEAF
from harpq.conditional_up import CAL_INPUT
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import MAPS
from harpq.mistral_spec import SHARDS
from harpq.refinement_regret import QUOTA,decision
from harpq.v4_prefix import HEAD
from harpq.w2_trellis import BOOK,open_descriptor
from harpq.w4_activation import CATALOG

CONTROL='down60-twopass'
ORIG='3bb09e0ccaf46d5dc2743fd10f9be85c7eab8eba7f30b8ed3a7fcc6cdf4843a2'
Q4='6a7e961206246cd0f9cd45e4eab282b959f96877672f2904e1e3191460662c59'


def audit(d,panel,full=False):
    p=d/'w2-bank';b=json.loads((p/'result.json').read_text());scope(b)
    cat=read(p/'catalog.json',b['catalog'],2<<20);open_descriptor(bound_bytes(p/'table.page',BOOK,4096))
    check((b['book'],cat['format'],cat['book'],cat['maps'],cat['shards'])==
          (BOOK,'HQTCBANK1',BOOK,MAPS,{k:v[1] for k,v in SHARDS.items()}) and set(cat['layers'])=={str(i) for i in range(32)},
          'wrong bank')
    sizes=np.zeros(3,'i8')
    for i in range(32):
        cm=cat['layers'][str(i)];exp=[n*((HEAD.size+36*c+4095)//4096*4096) for n,c in ((112,4096),(32,14336))]+[112*4*LEAF]
        check([cm[k] for k in ('up_bytes','down_bytes','joint_bytes')]==exp and len(cm['pages'])==112 and
              all(len(v)==6 and all(len(bytes.fromhex(h))==32 for h in v) for v in cm['pages']),'wrong bank geometry')
        sizes+=exp
        if full:
            for role,name,z in zip(('up','down','joint'),[f'model.layers.{i}.mlp.{x}_proj.g0' for x in ('up','down')]+[f'L{i:02d}.joint'],exp,strict=True):
                check((p/name).stat().st_size==z and sha256_file(p/name)==cm[role],'changed on-disk weights')
    seal=read(panel/'seal.json',SEAL);ids=np.load(BytesIO(bound_bytes(panel/'targets.npy',seal['targets'],65536)),allow_pickle=False)
    check(ids[:,:64].tobytes()==bound_bytes(panel/'inputs.i64',CAL_INPUT,32768),'different history')
    old=read(d/'regret-screen/result.json',ORIG);ext=read(d/'regret-q4/result.json',Q4);scope(old);scope(ext)
    p=d/'trellis-screen';r=json.loads((p/'result.json').read_text());scope(r);k=CONTROL
    check(len({v['scope'] for v in (old,ext,r,b)})==4 and old['inputs']==ext['inputs']==CAL_INPUT and
          (r['inputs'],r['fit'],r['manifest'],r['maps'],r['book'],r['vbank'],r['position'],r['witness_arm'])==
          (CAL_INPUT,CATALOG,MANIFEST,MAPS,BOOK,b['catalog'],[0,16],k) and r['reference_bytes']==old['reference_bytes'] and
          set(r['pins'])==set(r['routes'])=={k} and set(r['routes'][k])==set(NAMES),'different graph')
    check(all(t==('diag' if n.endswith('gate_proj') else list(QUOTA) if n.endswith('up_proj') else 'split-'+k)
              for n,t in r['routes'][k].items()),'different route')
    w=load(p/'witness.npz',r['witness'],8<<20)
    for i in range(32):
        pre=f'L{i:02d}_';ru,rd=(w[pre+k+'_'+n] for n in ('ru','rd'))
        check(all(v.dtype=='u1' and np.array_equal(np.sort(v),np.arange(112)) for v in (ru,rd)),'incomplete rankings')
        for key,n in [('x',4096),('gate',14336),('up',14336),('down',4096)]:
            v=w[pre+key];check(v.shape==(n,) and v.dtype=='f4' and np.isfinite(v).all(),'malformed witness')
    v={'trellis':evaluate(p,k,r['pins'][k],ids)[0],'v4':evaluate(d/'regret-screen',k,old['pins'][k],ids)[0],
       'q4':evaluate(d/'regret-q4','q4',ext['output'],ids)[0]}
    delta=contrast(v['trellis'],v['v4']);extdelta=contrast(v['trellis'],v['q4'])
    return dict(ppl={k:float(np.exp(y[:,16:].mean())) for k,y in v.items()},vs_v4=delta,vs_q4=extdelta,
                internal=decision(delta),external=extdelta['upper95_pct']<=1,targets=3072,bank_sizes=sizes.tolist(),
                applied_bytes=32*sum(QUOTA)*LEAF,book_bytes=4096)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('panel',type=Path)
    p.add_argument('--full',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    result=json.dumps(audit(a.root,a.panel,a.full),sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(result+'\n')
    print(result)
