"""Recompute the frozen decision from matched window sums and replay small Schur solves."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_ffn_floor import scope
from audit_live_funded import check
from harpq.block_codec_fit import INPUT
from harpq.channel_bands import LEAF
from harpq.conditional_up import VBANK
from harpq.lazy_experts import bound_bytes
from harpq.mistral_spec import SHARDS
from harpq.v4_feedback import encode_reference,screen,crossfit
from harpq.v4_prefix import BOOK,open_table


def checked(r,v,table,reverse=False):
    energy=[];drift=[];changes=np.zeros((2,2),'i8');max_identity=0.;prices=np.zeros(2,'i8')
    for i in range(32):
        z=v[str(i)];p=z['probe'];h,w,s=map(np.asarray,(p['h'],p['w'],p['s']));err=np.asarray(z['energy'])
        check((h.shape,w.shape,s.shape)==((12,12),(3,12),(3,3)) and len(p['codes'])==2,'wrong subproblem')
        for j,mode in enumerate((False,True)):
            ids=encode_reference(w,s,table,h,mode);check(np.array_equal(ids,p['codes'][j]),'Schur assignment mismatch')
        d=np.asarray(z['paid_drift']);c=np.asarray(z['changed']);identity=np.asarray(z['identity'])
        check(err.shape==(32,2,3) and d.shape==(2,32) and np.isfinite(d).all() and (d>=0).all() and
              c.shape==(2,2) and c.dtype.kind=='i' and ((c>0)&(c<=1024*1024)).all() and
              identity.shape==(2,) and np.all((identity>=0)&(identity<1e-8)),'invalid experiment receipt')
        amount=[8*r['reference_bytes'][f'model.layers.{i}.mlp.up_proj']//112,8*LEAF]
        check(z['price']==[amount,amount],'different packet geometry');prices+=amount
        energy.append(err);drift.append(d);changes+=c;max_identity=max(max_identity,float(identity.max()))
    e=np.asarray(energy);sl=slice(0,16) if reverse else slice(16,32);base=e[:,sl,1,0].sum(1)
    return e,dict(changed=changes.tolist(),sampled_frame_bytes=prices.tolist(),
                feedback_paid_drift_over_stock_error=float((np.asarray(drift)[:,1,sl].sum(1)/base).mean()),
                weights=32*1024*4096,max_decomposition_relative=max_identity,small_index_checks=32*2*3*3)


def audit(path,book,tiles=False):
    r=json.loads(path.read_text());scope(r);v=r['details'];table=open_table(bound_bytes(book,BOOK,4096))
    check(r['inputs']==INPUT and r['book']==BOOK and r['vbank']==VBANK and r['bf16_shards']=={n:a[1] for n,a in SHARDS.items()}
          and r['pins']['base']=='c2f5434d236e93ea52fee75d2e535ac13712f0bb8a0b712426375fcb88bdaea8'
          and set(v)==set(map(str,range(32))),'wrong inputs or altered baseline')
    if tiles:
        keys=('forward','reverse','dense')
        check(r['tile_stripes']==[7,23,39,55,71,87,103,110] and all(set(z)==set(keys) for z in v.values()),'wrong physical fold')
        cases={k:checked(r,{i:z[k] for i,z in v.items()},table,k=='reverse') for k in keys}
        return dict(**crossfit(*(cases[k][0] for k in keys)),proof={k:cases[k][1] for k in keys})
    check('tile_stripes' not in r,'unexpected tile mode')
    e,proof=checked(r,v,table);return dict(**screen(e),**proof)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('book',type=Path)
    p.add_argument('--tiles',action='store_true')
    a=p.parse_args();print(json.dumps(audit(a.receipt,a.book,a.tiles),indent=2,sort_keys=True,allow_nan=False))
