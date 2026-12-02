"""Real row designs; all fits stop at sample 1024, evaluation windows never select a setting."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_ffn_floor import scope,load
from audit_live_funded import check
from harpq.block_codec_fit import INPUT
from harpq.conditional_up import VBANK
from harpq.mistral_spec import SHARDS
from harpq.v4_unpaid_scale import refit,LAYERS,BANDS


def audit(p):
    r=json.loads((p/'result.json').read_text());scope(r)
    check(r['inputs']==INPUT and r['vbank']==VBANK and r['pins']['base']=='c2f5434d236e93ea52fee75d2e535ac13712f0bb8a0b712426375fcb88bdaea8'
          and r['bf16_shards']=={n:v[1] for n,v in SHARDS.items()} and set(r['designs'])==set(map(str,LAYERS)),'wrong teacher or fit inputs')
    sums=np.zeros((len(LAYERS),4,2));floor=[];changed=0;tiles={};counts=[];improved=0
    for j,i in enumerate(LAYERS):
        a=load(p/f'L{i:02d}.npz',r['designs'][str(i)],12<<20)
        x,old,y,g,mask,base,code=[a[k] for k in ('phi','scales','target','gate','unpaid','base','codes')]
        check(x.shape==(8,2048,64) and old.shape==(8,64) and old.dtype==np.float16 and
              code.shape==(8,1024) and code.dtype==np.uint8 and y.shape==g.shape==mask.shape==base.shape==(8,2048)
              and mask.dtype==bool and np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(g).all()
              and np.allclose((x*old[:,None]).sum(2),base,rtol=1e-9,atol=1e-11),'unbound features or carrier')
        w=g.astype('f8')**2*mask;opt=0.
        for t,band in enumerate(BANDS):
            v=x[t];s=old[t];yy=y[t];ww=w[t]
            new=refit(v[:1024],s,yy[:1024],ww[:1024]);changed+=int(np.sum(new!=s))
            check(new.nbytes==s.nbytes and not np.any(new[s==0]) and np.all(new>=(s.astype('f8')*.875).astype('f2'))
                  and np.all(new<=(s.astype('f8')*1.125).clip(0,65504).astype('f2')),'changed precision, bound or format')
            err=np.stack([(base[t]-yy)**2,(v@new.astype('f8')-yy)**2],axis=1)*ww[:,None]
            for u,sl in enumerate((slice(None,1024),slice(1024,1536),slice(1536,None),slice(1024,None))):
                sums[j,u]+=err[sl].sum(0)
            val=slice(1024,None);sw=np.sqrt(ww[val]);xx=v[val]*sw[:,None];want=yy[val]*sw
            ideal=np.linalg.lstsq(xx,want,rcond=None)[0];opt+=float(np.square(xx@ideal-want).sum())
            counts.append(int(mask[t,val].sum()));improved+=int(err[val,1].sum()<err[val,0].sum())
        check((sums[j,:,0]>0).all(),'no held out paid opportunity')
        ratios=sums[j,:,1]/sums[j,:,0];floor.append(opt/sums[j,3,0]);tiles[str(i)]=ratios.tolist()
    mean=(sums[:,:,1]/sums[:,:,0]).mean(0);wins=int(np.sum(sums[:,3,1]<sums[:,3,0]))
    return dict(ratios_train_half1_half2_holdout=mean.tolist(),layers=tiles,improved_layers=wins,improved_rows=improved,
        changed_scales=changed,available_scales=2048,minmax_unpaid_validation_positions=[min(counts),max(counts)],
        validation_oracle_continuous_floor_by_layer=floor,validation_oracle_continuous_floor_mean=float(np.mean(floor)),
        build_candidate=bool(mean[3]<=.99 and wins>=3 and max(mean[1:3])<1))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('d',type=Path);a=p.parse_args()
    print(json.dumps(audit(a.d),sort_keys=True,indent=2,allow_nan=False))
