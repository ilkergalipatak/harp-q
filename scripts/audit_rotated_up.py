"""Validate the rotation overlay and its blind full-model language and logical read plan."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_causal_gain import OLD_A
from audit_conditional_up import SEAL
from audit_ffn_floor import read,load,scope
from audit_live_funded import check
from audit_split_purchase import rank_masks
from audit_trellis_cal import Q4
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.channel_bands import LEAF
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.learned_bands import MAPS
from harpq.mistral_spec import SHARDS
from harpq.refinement_regret import decision
from harpq.rotated_up import descriptor,hadamard,signs
from harpq.split_purchase import spans
from harpq.v4_prefix import BOOK

OVERLAY='457f5b4ad7fb6e0f9d3cd4a2cd9be5f03a07934bc82dcaa64c5aefc1f922ff78'


def audit(d,qdir,panel,raw=False):
    b=d/'rotated-bank';p=d/'rotated-screen';prev=read(d/'correction-screen/result.json',OLD_A)
    br=json.loads((b/'result.json').read_text());r=json.loads((p/'result.json').read_text());cat=read(b/'catalog.json',OVERLAY,2<<20)
    qr=read(qdir/'regret-q4/result.json',Q4)
    for a in (prev,br,r,qr):scope(a)
    rot=sha256(descriptor()).hexdigest()
    check(len({t['scope'] for t in (prev,br,r,qr)})==4 and br['catalog']==r['overlay']==OVERLAY and
          (cat['format'],cat['book'],cat['map'],cat['parent'],cat['rotation'],cat['shards'])==(
          'HQRUP001',BOOK,MAPS,VBANK,rot,{k:h for k,(_,h) in SHARDS.items()}) and
          (b/'rotation.page').read_bytes()==descriptor() and r['rotation']==rot and set(br['stats'])==set(cat['layers'])=={str(i) for i in range(32)}
          and all(r[k]==prev[k] for k in ('reference_bytes','manifest','fit','inputs','book','vbank','maps','position'))
          and qr['inputs']==r['inputs']==CAL_INPUT and set(r['pins'])==set(r['routes'])=={'base','funded','rot'} and
          all(r['pins'][k]==prev['pins'][k] for k in ('base','funded')),'rotated build/scoring controls')
    ids=array(panel/'targets.npy',read(panel/'seal.json',SEAL)['targets']);w=load(p/'witness.npz',r['witness'],12<<20)
    largest=dot=base=child=0
    for i in range(32):
        tag=f'L{i:02d}';z=cat['layers'][str(i)];st=br['stats'][str(i)]
        check(len(z['parents'])==len(z['leaves'])==112 and z['child_bytes']==112*LEAF and
              z['base_bytes']==r['reference_bytes'][f'model.layers.{i}.mlp.up_proj'] and 0<=st['dot_error']<1e-5 and
              all(np.isfinite(x) and x>0 for x in st['weight_sse']),'incomplete overlay')
        if raw:
            for suffix,key in [('g0','g0'),('up','child')]:
                check(sha256_file(b/(tag+'.'+suffix))==z[key],'overlay whole-file mismatch')
        x=w[tag+'_unrotated'].astype('f8').reshape(-1,128);target=w[tag+'_x'].astype('f8').reshape(-1,128)
        y=(x*signs(i))@hadamard();err=float(np.linalg.norm(y-target)/np.linalg.norm(target))
        check(err<1e-6,'independent CPU rotation differs');largest=max(largest,err);dot=max(dot,st['dot_error'])
        base+=z['base_bytes'];child+=z['child_bytes']
    bmap={};loss={}
    for k in ('base','funded','rot'):
        q=(20,60,12 if k=='base' else 11,0);tr=r['routes'][k]
        check(set(tr)==set(NAMES) and all(t==('diag' if n.endswith('gate_proj') else list(q) if n.endswith('up_proj')
                     else 'split-'+k) for n,t in tr.items()),'unexpected rotation route')
        amount=count=0
        for i in range(32):
            key=f'L{i:02d}_{k}_';e=spans(*rank_masks(w[key+'ru'],w[key+'rd'],q));amount+=sum(z for _,z in e);count+=len(e)
        bmap[k]=dict(selected_bytes=amount,requests=count)
        loss[k]=evaluate(p,k,r['pins'][k],ids)[0]
    loss['q4']=evaluate(qdir/'regret-q4','q4',qr['output'],ids)[0]
    deltas={k:contrast(loss['rot'],loss[k]) for k in ('base','funded','q4')}
    return dict(windows=64,targets=3072,overlay_bytes=dict(base=base,child=child,descriptor=4096),
                max_original_dot_rel_l2=dot,max_input_rotation_rel_l2=largest,logical=bmap,
                conservative_rotated_bytes=bmap['rot']['selected_bytes']+32*4096,
                ppl={k:float(np.exp(v[:,16:].mean())) for k,v in loss.items()},vs=deltas,
                internal=decision(deltas['base']) and deltas['funded']['upper95_nll']<0,external=deltas['q4']['upper95_pct']<=1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('study','previous','panel'):p.add_argument(n,type=Path)
    p.add_argument('--raw',action='store_true');a=p.parse_args()
    print(json.dumps(audit(a.study,a.previous,a.panel,a.raw),indent=2,sort_keys=True,allow_nan=False))
