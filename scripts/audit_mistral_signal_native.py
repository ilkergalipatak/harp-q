"""Rebuild the engineering fixture's plan, traffic and parity from CPU evidence only."""
import argparse
import json
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file
from audit_mistral_signal import array,read


def audit(root):
    fit,g,n=[read(root/k) for k in ('fit.json','gate.json','native/report.json')]
    f=np.array(g['feature']);rows=[int(f.argmin()),int(f.argmax())];cut=float(np.median(fit['feature']))
    rule=dict(low='mid',high='stride',cut=cut,baseline='mid')
    if (n['kind']!='engineering_median_not_learned' or n['rule']!=rule or fit['fixture_cut']!=cut or
            g['fit_sha256']!=sha256_file(root/'fit.json') or n['gate_sha256']!=sha256_file(root/'gate.json')
            or len(n['windows'])!=2 or len(n['steps'])!=20):raise ValueError('wrong engineering contract')
    raw=array(root/'native','logits',n['logits']);errors=[]
    if raw.shape!=(2,10,32000) or raw.dtype!=np.float32:raise ValueError('wrong native coverage')
    for i,j in enumerate(rows):
        u=n['windows'][i];branch='mid' if f[j]<=cut else 'stride'
        if (u['row']!=j or u['oracle']!=f[j] or u['arm']!=branch or
            ('mid' if u['live']<=cut else 'stride')!=branch or not np.isclose(u['live'],f[j],atol=.002,rtol=2e-4)):
            raise ValueError('changed measured signal')
        for t in range(10):
            s=n['steps'][10*i+t];cold=int(i==t==0);stages=64 if t<8 else 72;c=s['counts']
            if ((s['row'],s['t'],s['arm'])!=(j,t,'w4' if t<8 else branch) or c!=dict(
                requests=368*stages,chunks=368*stages,gpu_hits=1024*(1-cold),ram_hits=1024*(1-cold),
                gpu_evictions=0,ram_evictions=0,status_d2h=4*(224+368*stages),
                ssd_physical=59310080*stages-503316480*(1-cold),
                weight_h2d=57941184*stages-267407360*(1-cold),ssd_logical=57941184*stages-499163136*(1-cold))):
                raise ValueError('changed native step')
        d=root/'gate'/branch
        if sha256_file(d/'report.json')!=g['rows'][branch]['source_sha256']:raise ValueError('wrong dense source')
        gold=array(d,'logits',read(d/'report.json')['logits'])[j,:10]
        if (not np.isfinite(raw[i]).all() or not np.isfinite(gold).all() or
                not np.array_equal(raw[i].argmax(-1),gold.argmax(-1)) or not np.allclose(raw[i],gold,rtol=.002,atol=.002)):
            raise ValueError('native/dense mismatch')
        errors.append(float(np.abs(raw[i]-gold).max()))
    if n['elements']!=raw.size or n['max_abs']!=max(errors):raise ValueError('wrong native summary')
    return dict(windows=rows,threshold=cut,elements=int(raw.size),max_abs=max(errors),
                report_sha256=sha256_file(root/'native/report.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=audit(a.root)
    with a.output.open('x') as out:json.dump(r,out,sort_keys=True,allow_nan=False)
    print(r,flush=True)
