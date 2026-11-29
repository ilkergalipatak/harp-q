"""Offline three-layer audit: chain, dense oracle, block-zero anchor and physical read witnesses."""
import argparse
from itertools import chain
import hashlib
import json
from pathlib import Path
import numpy as np
from audit_mixtral_phase import tensor_shapes
from audit_mixtral_traffic import inventory,verify_trace
from audit_mixtral_vo import checked
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_depth import depth_summary,extended_summary,compulsory_reads,new_panel,NEW_IDS_SHA
from harpq.mixtral_horizon import token_errors
from harpq.mixtral_phase import packet_plan,read_panel
from harpq.mixtral_wsl import verify_admission
from harpq.mixtral_plan import FIRST_SHA
from mixtral_panel_inputs import RECEIPT,TABLE
from prepare_mixtral_block import dump,require

ANCHOR='13b0c4e4d19eb25e9cf12216ca9f61a9f4441663a97416224f1a60d3a6657e93'


def run(a):
    deep=a.extended; layers=5 if deep else 3
    pins=json.loads(bound_bytes(a.packs/'pins.json',a.pin_sha,65536))
    require(len(pins)==layers and pins[0]==dict(receipt=RECEIPT,table=TABLE),'receipt chain')
    old=None if deep else json.loads(bound_bytes(a.anchor,ANCHOR,1<<20))
    ids=new_panel(a.panel) if deep else read_panel(a.panel,long_decode=True);input_dir=a.root/'inputs'
    require((deep or ids[1:].tolist()==old['ids']) and json.loads((input_dir/'meta.json').read_bytes())==
            dict(ids=ids.tolist(),rows=sha256_file(input_dir/'rows.npy'),shard=FIRST_SHA),'wrong panel')
    rows=np.load(input_dir/'rows.npy',allow_pickle=False)
    require(rows.shape==(9,62,4096) and rows.dtype==np.float32 and np.isfinite(rows).all(),'invalid embeddings')
    inputs=[hashlib.sha256(row.tobytes()).hexdigest() for row in rows]
    catalogs=[]
    for i,pin in enumerate(pins):
        d=a.base_package if not i else a.packs/str(i)
        receipt=json.loads(bound_bytes(d/'receipt.json',pin['receipt'],65536))
        require(not i or receipt['layer']==i,'wrong package layer')
        catalogs.append(inventory(d,receipt))
    reports={};jobs=('bf16','dense33','trace33','dense32','trace32')
    for name in jobs:
        r=json.loads((a.root/name/'report.json').read_bytes())
        verify_admission(a.gpu,r['admission'])
        require((r['gpu'],r['pins'],r['mode'],r['arm'],len(r['data']))==
                (a.gpu,a.pin_sha,'bf16' if name=='bf16' else name[:-2],0 if name=='bf16' else int(name[-2:]),9*layers),
                'wrong worker identity')
        reports[name]=r['data']
    errs={p:np.zeros((layers,8,56)) for p in (32,33)}
    maxabs={p:[{} for _ in pins] for p in errs};routes={p:[] for p in errs}
    for j in range(9):
        prior=dict.fromkeys(jobs,inputs[j])
        for i in range(layers):
            vals={}
            for name in jobs:
                rec=reports[name][layers*j+i]
                require((rec['case'],rec['layer'],rec['input'])==(j,i,prior[name]),'broken activation chain')
                vals[name]=checked(a.root/name/f'{j}-{i}.npz',rec,tensor_shapes(62))
                prior[name]=rec['hashes']['hidden']
            for p in (33,32):
                native,dense=vals[f'trace{p}'],vals[f'dense{p}']
                require(np.array_equal(native['top2'],dense['top2']),f'ordered top2 mismatch: {j}/{i}/{p}')
                for k in ('hidden','router','key','value'):
                    require(np.allclose(native[k],dense[k],atol=.002,rtol=.002),f'oracle mismatch: {j}/{i}/{p}/{k}')
                    m=maxabs[p][i];m[k]=max(m.get(k,0),float(np.max(np.abs(native[k]-dense[k]))))
                routes[p].append((j,i,dense['top2'].tolist()))
                if j:
                    err=token_errors(native['hidden'],vals['bf16']['hidden']);errs[p][i,j-1]=err
                    if i==0 and not deep:
                        expected=old['arms'][str(p)]['cases'][j-1]
                        require(np.allclose(err,expected['decode_relative_l2'],atol=1e-10,rtol=0) and
                            expected['top2']==native['top2'].tolist(),'published block-zero checkpoint differs')
            for k in ('hidden','router','top2','key','value'):
                s=(slice(None),slice(None),slice(6)) if k in ('key','value') else slice(6)
                require(np.array_equal(vals['trace33'][k][s],vals['trace32'][k][s]),'prefill not identical')
    trace_hashes={}
    for p,trace in routes.items():
        log=a.root/f'trace{p}.stderr'
        def expected():
            seen=[set() for _ in pins]
            for j,i,rows in sorted(trace,key=(lambda r:(r[1],r[0])) if deep else (lambda r:(r[0],r[1]))):
                plan=packet_plan(p,j,rows,*catalogs[i],62)
                if deep:yield from compulsory_reads(plan,seen[i],reports[f'trace{p}'][layers*j+i]['io'])
                else:yield from plan
        with log.open() as f:
            verify_trace(f,expected())
        trace_hashes[p]=sha256_file(log)
    dump(a.out,dict(summary=(extended_summary if deep else depth_summary)(errs[32],errs[33]),
                    cases=8,decode=56,panel=ids[1:].tolist(),gpu=a.gpu,pins=a.pin_sha,
                    anchor=NEW_IDS_SHA if deep else ANCHOR,oracle_max=maxabs,traces=trace_hashes))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('packs','root','panel','base-package','anchor','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--pin-sha',required=True);p.add_argument('--gpu',required=True);p.add_argument('--extended',action='store_true')
    run(p.parse_args())
