"""Reconstruct the blind GGUF panel scores, check full inventory, compare two math backends."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import numpy as np

from audit_conditional_up import SEAL
from audit_ffn_floor import read,scope
from audit_v4_reuse import RECEIPTS,ARM
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.conditional_up import CAL_INPUT
from harpq.ffn_floor import contrast
from harpq.integrity import sha256_file
from harpq.mistral_gguf_control import layout,agreement
from price_q4_endpoint import GG
from v4_temperature_study import QREC


def audit(graph,external,stock,panel):
    seal=read(panel/'seal.json',SEAL); ids=array(panel/'targets.npy',seal['targets'])
    qp=read(external/'result.json',QREC['A']); old=read(stock/'result.json',RECEIPTS['screen'][1])
    g=json.loads((graph/'result.json').read_text())
    for rec in (qp,old,g):scope(rec)
    if (len({r['scope'] for r in (qp,old,g)})!=3 or not all(r['inputs']==CAL_INPUT for r in (qp,old,g,seal))
            or g['gguf']!=GG or qp['gguf']!=GG or g['lib']!='456295990f954ebece84ea651d47bec46eb2e13d01f397d921ec3c9897edd490'):
        raise ValueError('different cohort or weights')
    spec=layout();inv=g['tensors']
    if set(inv)!=set(spec):raise ValueError('incomplete model')
    tally=Counter()
    for n,(name,shape,heads) in spec.items():
        wire,kind,nel,h=inv[n]
        if (wire!=name or nel!=int(np.prod(shape)) or not re.fullmatch('[a-f0-9]{64}',h)
                or kind not in (('F32',) if len(shape)==1 else ('Q4_K','Q6_K'))):raise ValueError('invalid tensor receipt')
        tally[kind]+=1
    if tally!={'Q4_K':193,'Q6_K':33,'F32':65}:raise ValueError('incorrect source types')
    a,ta=evaluate(graph,'graph',g['output'],ids);b,tb=evaluate(external,'q4',qp['output'],ids)
    c,tc=evaluate(stock,ARM,old['pins'][ARM],ids)
    return dict(inputs=CAL_INPUT,source=GG,receipt=sha256_file(graph/'result.json'),weights=sum(x[2] for x in inv.values()),
                tensors=dict(tally),ppl={k:float(np.exp(z[:,16:].mean())) for k,z in (('graph',a),('external',b),('stock',c))},
                graph_external=agreement(a,b,ta,tb),stock_graph=contrast(c,a),stock_external=contrast(c,b),
                graph_external_paired=contrast(a,b),torch=g['torch'],host_peak=g['host_peak'],gpu_peak=g['gpu_peak'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('graph','external','stock','panel','out'):p.add_argument(n,type=Path)
    a=p.parse_args(); result=audit(a.graph,a.external,a.stock,a.panel)
    with a.out.open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
