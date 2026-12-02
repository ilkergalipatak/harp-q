"""Replay the registered full-model same-price W2-scale screen without Torch or model weights."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_ffn_floor import read,load,scope
from audit_live_funded import check
from audit_split_purchase import rank_masks
from audit_v4_reuse import ARM,RECEIPTS
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.block_codec_fit import INPUT
from harpq.channel_bands import LEAF
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.learned_bands import MAPS
from harpq.mistral_spec import SHARDS
from harpq.refinement_regret import QUOTA,decision
from harpq.split_purchase import spans,INPUT_C,SEAL_C
from harpq.v4_prefix import BOOK
from v4_temperature_study import QREC


def audit(d,panel,qdir,prior,phase,raw=False,schur_table=None):
    candidate='schur' if schur_table else 'scale';kind='schur' if schur_table else 'unpaid'
    arms=('base','parent-only','child-only',candidate);confirm=phase=='confirm'
    b=d/(kind+'-bank');p=d/(kind+'-'+phase);br=json.loads((b/'result.json').read_text())
    cat=read(b/'catalog.json',br['catalog'],2<<20);r=json.loads((p/'result.json').read_text())
    q=read(qdir/'result.json',QREC['C' if confirm else 'A']);old=read(prior/('reuse-'+phase)/'result.json',RECEIPTS[phase][1])
    seal=read(panel/'seal.json',SEAL_C if confirm else SEAL);ids=array(panel/'targets.npy',seal['targets'])
    for o in (br,r,q,old):scope(o)
    check(len({o['scope'] for o in (br,r,q,old)})==4 and br['inputs']==INPUT==cat['inputs'] and
          br['pins']['base']=='c2f5434d236e93ea52fee75d2e535ac13712f0bb8a0b712426375fcb88bdaea8' and
          (cat['format'],cat['parent'],cat['map'],cat['book'],cat['shards'])==('HQSCUP01' if schur_table else 'HQUSUP01',VBANK,MAPS,BOOK,{n:v[1] for n,v in SHARDS.items()}) and
          r['overlay']==br['catalog'] and r['pins']['base']==old['pins'][ARM] and set(r['pins'])==set(arms) and
          all(r[k]==old[k] for k in ('manifest','maps','book','vbank','fit','reference_bytes','inputs')) and
          r['inputs']==(INPUT_C if confirm else CAL_INPUT)==seal['inputs']==q['inputs'],'wrong source or controls')
    witness=load(p/'witness.npz',r['witness'],16<<20);loss={};parent=child=changed=newchild=0;err=np.zeros(2)
    if schur_table:
        from audit_schur import audit as validate_encoder
        certificate=validate_encoder(b/'result.json',schur_table,bank=True)
    for i in range(32):
        tag=f'L{i:02d}';z=cat['layers'][str(i)];n=f'model.layers.{i}.mlp.up_proj'
        check(z['base_bytes']==r['reference_bytes'][n] and z['child_bytes']==112*LEAF and
              len(z['parents'])==len(z['leaves'])==112,'invalid price')
        parent+=z['base_bytes'];child+=z['child_bytes']
        if not schur_table:
            t=br['stats'][str(i)]
            check(t['numpy_rows']==1 and 0<t['changed']<=14336*64 and 0<=t['reencoded']<=14336*32 and
                  0<=t['paid_sse'][1]<=t['paid_sse'][0],'invalid regression receipt')
            changed+=t['changed'];newchild+=t['reencoded'];err+=t['paid_sse']
        if raw:
            check(sha256_file(b/(tag+'.g0'))==z['g0'] and sha256_file(b/(tag+'.up'))==z['child'],'overlay differs')
    for k in arms:
        tr=r['routes'][k]
        check(set(tr)==set(NAMES) and all(t==('diag' if n.endswith('gate_proj') else list(QUOTA) if n.endswith('up_proj')
              else 'split-'+k) for n,t in tr.items()),'different quota')
        for i in range(32):
            key=f'L{i:02d}_{k}_';parts=spans(*rank_masks(witness[key+'ru'],witness[key+'rd'],QUOTA))
            check(sum(n for _,n in parts)==92*LEAF,'different paid prefix')
        loss[k]=evaluate(p,k,r['pins'][k],ids)[0]
    loss['q4']=evaluate(qdir,'q4',q['output'],ids)[0]
    vs={k:contrast(loss[k],loss['base']) for k in arms[1:]};external=contrast(loss[candidate],loss['q4'])
    stats=dict(encoder=certificate) if schur_table else dict(changed_scales=changed,w4_groups_new=newchild,old_new_paid_sse=err.tolist())
    return dict(targets=3072,fit_positions=2048,parent_bytes=parent,child_bytes=child,
                logical_optional=32*92*LEAF,**stats,
                ppl={k:float(np.exp(y[:,16:].mean())) for k,y in loss.items()},vs_base=vs,vs_q4=external,
                internal=decision(vs[candidate]),external=external['upper95_pct']<=1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('d','panel','qdir','prior'):p.add_argument(k,type=Path)
    p.add_argument('phase',choices=('screen','confirm'));p.add_argument('--raw',action='store_true')
    p.add_argument('--schur-table',type=Path);a=p.parse_args()
    print(json.dumps(audit(a.d,a.panel,a.qdir,a.prior,a.phase,a.raw,a.schur_table),sort_keys=True,indent=2,allow_nan=False))
