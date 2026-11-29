"""Regression only: every old target vs a newly executed full-prefix compressed vocabulary."""
import argparse,json,math
from pathlib import Path
import numpy as np
from audit_k_tail import bounded,npfile,need,verify_admission,GPU,sha256_file

PREVIOUS='d7bf6464bdee52cc3fb516ae871d29086d6eef71e41e4e13c3f6f58648a015c3'


def audit(study,previous):
    arch=bounded(previous/'audit.json',PREVIOUS);d=study/'aux-panels/run';ref=previous/'out/holdout/full'
    need((d/'view.json').read_bytes()==(ref/'view.json').read_bytes(),'different pack inventory')
    results={}
    for i,cohort in enumerate(('wiki','play'),1):
        tag=f'{cohort}-full';p=d/(tag+'.json');r=json.loads(p.read_bytes());verify_admission(GPU,r['idle'])
        old=bounded(ref/(tag+'.json'),arch['source'][cohort+':'+tag])
        for n in ('panel','omit','seal','gpu','manifest','certificate','split','tag','traffic','aux'):
            need(r[n]==old[n],'different model, tokens or traffic')
        need(r['vocabulary']==[[i*4096,128],[i*32000,128]],'unexpected tiled vocabulary access')
        x=npfile(d/(tag+'.npy'),r['targets']);y=npfile(ref/(tag+'.npy'),old['targets'])
        need(x.shape==y.shape==(64,64) and x.dtype==y.dtype==np.float64 and np.isfinite([x,y]).all() and
             np.allclose(r['windows'],x.mean(1),atol=1e-11,rtol=0),'bad target losses')
        max_abs=float(abs(x-y).max());relative=math.expm1(float((x-y).mean()))
        results[cohort]=dict(max_abs=max_abs,ppl_fraction=relative,old_ppl=math.exp(y.mean()),
                             new_ppl=math.exp(x.mean()),targets=x.size,source=sha256_file(p),
                             passed=max_abs<=.0001 and abs(relative)<=.00001)
    return dict(panels=results,passed=all(v['passed'] for v in results.values()),prior=PREVIOUS)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('previous',type=Path)
    a=p.parse_args();print(json.dumps(audit(a.study,a.previous),sort_keys=True,allow_nan=False))
