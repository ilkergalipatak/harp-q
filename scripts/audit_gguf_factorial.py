"""Accept reciprocal role results only if both endpoints replay their independent controls."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_ffn_floor import read,load,scope
from audit_gguf_control import audit as control
from audit_v4_reuse import RECEIPTS,ARM
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.ffn_floor import NAMES
from harpq.integrity import sha256_file
from harpq.mistral_gguf_control import ARMS,breakdown,inventory_digest
from harpq.refinement_regret import QUOTA


def audit(f,graph,external,stock,panel,*,parent=None):
    chk=control(graph,external,stock,panel)
    if not chk['graph_external']['pass']:raise ValueError('GGUF control not qualified')
    ids=array(panel/'targets.npy',read(panel/'seal.json',SEAL)['targets'])
    # The raw experiment ledger binds the original cgroup receipt; a fresh valid
    # run has a different unit/peak. Pin its deterministic predictions and all weights.
    g=json.loads((graph/'result.json').read_text())
    if (g['output']!='24c89547d63dc64220650713314e11b44c8207634450a056cc1d3e2c4707a213' or
            inventory_digest(g['tensors'])!='214c1c04177019a436740502234557a2e5ccf58e6bd28f8a35921290aeb850b4'):
        raise ValueError('different conventional endpoint')
    old=read(stock/'result.json',RECEIPTS['screen'][1]);r=json.loads((f/'result.json').read_text());scope(r)
    keys={''.join(map(str,k)) for k in ARMS}
    if (set(r['pins'])!=keys or set(r['routes'])!=keys or r['scope'] in (g['scope'],old['scope'])
            or any(r[k]!=g[k] for k in ('gguf','inputs','lib','tensors'))
            or any(r[k]!=old[k] for k in ('reference_bytes','inputs','fit','manifest','vbank'))):
        raise ValueError('different endpoints')
    endpoints=[('000',graph,'graph',g['output']),('111',stock,ARM,old['pins'][ARM])]
    if parent is not None:
        main=json.loads((parent/'result.json').read_text());scope(main)
        if (r.get('factors')!='gate-up-down' or main['scope'] in (r['scope'],g['scope'],old['scope'])
                or main['pins']['110']!='fd07ef33856e6a93fbf838f947a7ed63a5f8dfefb611ba4e4747602a61491ad1'
                or any(main[k]!=r[k] for k in ('inputs','tensors','reference_bytes','gguf'))):raise ValueError('wrong FFN intervention')
        endpoints[0]=('000',parent,'110',main['pins']['110'])
    elif r.get('factors','aux-attention-ffn')!='aux-attention-ffn':raise ValueError('wrong role intervention')
    for name,src,key,pin in endpoints:
        curr=load(f/(name+'.npz'),r['pins'][name],16<<20);ref=load(src/(key+'.npz'),pin,16<<20)
        if set(curr)!=set(ref) or any(not np.array_equal(curr[k],ref[k]) for k in ref):
            raise ValueError('endpoint predictions changed: '+name)
    loss={};ppl={}
    for arm in ARMS:
        k=''.join(map(str,arm));routes=r['routes'][k]
        expected={n:'diag' if n.endswith('gate_proj') else list(QUOTA) if n.endswith('up_proj') else 'split-'+k for n in NAMES} if arm[2] else {}
        if parent is not None:
            # Gate activation and up ranks are computed for all arms, even when conventional
            # endpoints are identical at both precisions; this records no disk transaction.
            expected={n:'diag' if n.endswith('gate_proj') else list(QUOTA) if n.endswith('up_proj') else 'split-'+k
                      for n in NAMES if not n.endswith('down_proj') or arm[2]}
        if routes!=expected:raise ValueError('wrong packet policy')
        ls,_=evaluate(f,k,r['pins'][k],ids);loss[arm]=ls;ppl[k]=float(np.exp(ls[:,16:].mean()))
    roles=breakdown(loss)
    if parent is not None:roles=dict(zip(('gate','up','down'),roles.values(),strict=True))
    return dict(receipt=sha256_file(f/'result.json'),endpoints_exact=True,targets=3072,ppl=ppl,
                roles=roles,control=chk,gpu_peak=r['gpu_peak'],host_peak=r['host_peak'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('f','graph','external','stock','panel','out'):p.add_argument(n,type=Path)
    p.add_argument('--parent',type=Path)
    a=p.parse_args();v=audit(a.f,a.graph,a.external,a.stock,a.panel,parent=a.parent)
    with a.out.open('x') as stream:json.dump(v,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')
