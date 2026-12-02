"""Audit independent row confirmation; verify the same converter's full-bank certificate."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_ffn_floor import read,scope
from audit_live_funded import check
from harpq.block_codec_fit import INPUT
from harpq.channel_bands import LEAF
from harpq.conditional_up import VBANK
from harpq.lazy_experts import bound_bytes
from harpq.mistral_spec import SHARDS
from harpq.v4_feedback import confirm_assignment,encode_reference
from harpq.v4_prefix import BOOK,open_table


def audit(receipt,table_path,bank=False):
    r=json.loads(receipt.read_text());scope(r);table=open_table(bound_bytes(table_path,BOOK,4096))
    check(r['rule']==('schur-bank' if bank else 'schur-verify') and r['vbank']==VBANK and r['inputs']==INPUT and
          r['bf16_shards']=={k:v[1] for k,v in SHARDS.items()} and set(r['details'])==set(map(str,range(32))) and
          r['pins']['base']=='c2f5434d236e93ea52fee75d2e535ac13712f0bb8a0b712426375fcb88bdaea8',
          'altered confirmation or fit source')
    n=112 if bank else 96;folds=1 if bank else 2;total=np.zeros(2,'i8');rows=[];indices=0
    cat=read(receipt.parent/'catalog.json',r['catalog'],2<<20) if bank else None
    for i in range(32):
        z=r['details'][str(i)];cost=[n*(r['reference_bytes'][f'model.layers.{i}.mlp.up_proj']//112),n*LEAF]
        changed=np.asarray(z['changed'])
        check(z['price']==[cost]*folds and changed.shape==(folds,2) and
              ((changed>0)&(changed<=n*128*1024)).all() and len(z['probe'])==folds*2,'different rate or evidence')
        for p in z['probe']:
            h,w,s=map(np.asarray,(p['h'],p['w'],p['s']))
            check((h.shape,w.shape,s.shape)==((12,12),(2,12),(2,3)) and
                  np.array_equal(encode_reference(w,s,table,h,False),p['codes']),'wrong actual vector assignment')
            indices+=6
        total+=cost
        if bank:
            layer=cat['layers'][str(i)]
            check(z['energy'] is None and [layer['base_bytes'],layer['child_bytes']]==cost and
                  len(layer['parents'])==len(layer['leaves'])==112,'incomplete bank')
        else:rows.append(z['energy'])
    base=dict(frame_bytes=total.tolist(),checked_real_indices=indices,weights=32*n*128*4096)
    if bank:return dict(**base,catalog=r['catalog'])
    x=np.asarray(rows);check(x.shape==(32,2,32,2,2),'incomplete windows')
    return dict(**base,**confirm_assignment(x[:,0],x[:,1]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('table',type=Path)
    p.add_argument('--bank',action='store_true');a=p.parse_args()
    print(json.dumps(audit(a.receipt,a.table,a.bank),sort_keys=True,indent=2,allow_nan=False))
