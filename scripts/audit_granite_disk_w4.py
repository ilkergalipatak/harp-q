"""Reconstruct the registered development gates on CPU from sealed, live GPU evidence."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_last_language import bf16
from audit_granite_pair import ledger
from audit_granite_rtn_cache import SLOTS,MANIFEST
from audit_granite_selected import data,read,require,GPU
from harpq.granite_disk_w4 import charge,decision,language_decision,verify_masks
from harpq.granite_native_cache import slot_map
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission


def audit(root,study,pin):
    receipt=study/'receipts.sha256'
    require(sha256_file(receipt)==pin,'altered receipt ledger')
    pins=ledger(receipt);places=('control','tight','wide')
    require(set(pins)=={'admission.json'}|{p+'-'+c+'/receipt.json' for p in places for c in 'AB'},'incomplete study')
    verify_admission(GPU,read(study/'admission.json',pins['admission.json']))
    ranks=read(root/'rtn-cache-v1/ranks.json',SLOTS)['frequency']
    oldpins=ledger(Path(__file__).resolve().parents[1]/'docs/evidence/granite-rtn-mixed.sha256')
    cells={}
    for label,pp,base in zip('AB',(DEV,GROUP_DEV),bf16(root),strict=True):
        old='rtn-mixed-v1/dynamic-'+label;dyn=oldpins[old+'/result.json'];r=read(root/old/'result.json',dyn)
        require(r['panel']==pp and r['gpu']==GPU,'wrong historical comparator')
        with data(root/old/'quality.npz',r['quality']) as f:native,top=f['loss'],f['pred']
        with data(root/old/'witness.npz',r['witness']) as f:oldroutes=f['ordered'].reshape(64,64,24,8)
        for width,place in enumerate(places):
            name=place+'-'+label;dir_=study/name;path=name+'/receipt.json';cell=read(study/path,pins[path])
            require((cell['gpu'],cell['pack'],cell['slots'],cell['panel'],cell['dynamic'],cell['placement'])==
                    (GPU,MANIFEST,SLOTS,pp,dyn,place),'wrong cohort, hardware or pack')
            slots=(np.frombuffer(slot_map(ranks,True,width=width),'u1').reshape(24,32) if width
                   else np.ones((24,32),'u1'))
            with data(dir_/'quality.npz',cell['quality']) as f:loss,pred,route=f['loss'],f['pred'],f['routes']
            with data(dir_/'witness.npz',cell['witness']) as f:
                ids=f['ordered'];require(ids.shape==(64,64,24,8) and ids.dtype==np.uint8,'wrong routes')
                verify_masks(ids,slots,f['low'],f['high'])
            require(np.array_equal(route,np.sort(ids,-1)) and pred.shape==loss.shape==(64,64) and
                    loss.dtype==np.float64 and (loss>=0).all() and pred.dtype==np.int32 and
                    ((pred>=0)&(pred<49152)).all(),'bad score artifact')
            if not width:
                require(np.array_equal(loss,native) and np.array_equal(pred,top) and np.array_equal(ids,oldroutes),
                        'could not reproduce unchanged dynamic control')
                continue
            lang=language_decision(loss,native,base);totals=np.zeros((2,3),'i8');eligible=0
            # Keep reconstruction memory bounded; each 64-position window has independent retention.
            for windows in np.array_split(ids,16):
                bill=charge(windows,slots)
                require(np.array_equal(bill['control'][...,0],bill['candidate'][...,0]),'read count changed')
                totals+=np.stack([bill[k][:,16:].sum((0,1)) for k in ('control','candidate')])
                eligible+=int(bill['w4_pairs'][:,16:].sum())
            (reads,oldbytes,_),(reads2,newbytes,_)=totals.tolist()
            require(oldbytes-newbytes==eligible*393216,'different W4 geometry')
            cells[name]=dict(language=lang,ppl=float(np.exp(loss.mean())),control_ppl=float(np.exp(native.mean())),
                       bf16_ppl=float(np.exp(base.mean())),pred_changes=int((pred!=top).sum()),
                       ordered_changes=int((ids!=oldroutes).any(-1).sum()),
                       set_changes=int((route!=np.sort(oldroutes,-1)).any(-1).sum()),
                       reads=reads,eligible=eligible,control_file=oldbytes,w4_file=newbytes,
                       file_reduction=1-newbytes/oldbytes,bytes_pass=decision(oldbytes,newbytes,reads,reads2))
    return dict(receipts=pin,targets_per_cell=4096,priced_positions_per_cell=3072,router_rows_per_cell=98304,
                cells=cells,passes=all(v['language']['passes'] and v['bytes_pass'] for v in cells.values()),
                physical_io=False,measured_latency=False,held_out=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('root','study'):parser.add_argument(key,type=Path)
    parser.add_argument('pin');a=parser.parse_args()
    print(json.dumps(audit(a.root,a.study,a.pin),sort_keys=True,allow_nan=False))
