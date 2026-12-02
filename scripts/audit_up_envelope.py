"""Replay the Mistral up-projection quality controls and the warm guest-byte bound."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_conditional_up import SEAL
from audit_exact_host_ranges import LEDGERS, ledger, verified
from audit_ffn_floor import read, scope
from audit_gguf_factorial import audit as factorial
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.ffn_floor import contrast
from harpq.block_codec_fit import INPUT
from harpq.w4_activation import CATALOG, FIT
from harpq.up_envelope import price
from harpq.v4_frame_store import PAYLOAD
from harpq.v4_link_floor import payload
from v4_temperature_study import QREC


def window_effect(a,b):
    a,b = (np.asarray(x,dtype='f8') for x in (a,b))
    if a.shape != (32,) or b.shape != a.shape or not np.isfinite([a,b]).all():
        raise ValueError('invalid calibration windows')
    delta = a - b
    samples = np.random.default_rng(620476).integers(32, size=(10000,32))
    pct = lambda n: float(100*np.expm1(n))
    halves = [pct(x.mean()) for x in np.split(delta, 2)]
    upper = pct(np.quantile(delta[samples].mean(1), .95))
    return dict(paired_pct=pct(delta.mean()), upper95_pct=upper, halves=halves,
                improved_windows=int((delta<0).sum()), pass_gate=max(upper,*halves)<=1)


def calibration(b,receipt):
    q, u = (receipt['arms'][k] for k in ('q4', 'up2'))
    folder = b/'balance-portable-v1/balance-fit'
    pins = ledger('mistral-up-balance.sha256')
    r = read(folder/'result.json', pins['balance-fit/result.json'])
    scope(r)
    if (r['inputs']!=INPUT or receipt['inputs']!=INPUT or receipt['labels']!=FIT or
            r['fit']!=CATALOG or r['pins']['base']!=pins['balance-fit/base.npz']):
        raise ValueError('stock did not use the calibration inputs')
    ids = array(b/'w4a-evidence-v1/panel/fit.npy', FIT)
    stock = evaluate(folder,'base',r['pins']['base'],ids,rows=32)[0][:,16:].mean(1)
    return dict(ppl={k:float(np.exp(np.mean(v))) for k,v in
                     [('q4',q['row_nll']),('up2',u['row_nll']),('archived_harp',stock)]},
                up2_vs_q4=window_effect(u['row_nll'],q['row_nll']),
                harp_vs_q4=window_effect(stock,q['row_nll']),
                correct=dict(q4=sum(q['correct']), up2=sum(u['correct'])),
                top1_agree=sum(receipt['top1_matches']), targets=1536)


def quality(b):
    folder = b/'gguf-control-study-v1'
    f, g, parent = (folder/n for n in ('gguf-ffn-v1','gguf-control-v1','gguf-factorial-v1'))
    external, stock = b/'regret-proof-a/regret-q4', b/'v4-reuse-evidence-v1/reuse-screen'
    panel = b/'conditional-up-evidence-v1/panel'
    pins = ledger('mistral-gguf-control.sha256')
    for source in (f,g,parent):
        verified(source/'result.json', pins[source.name+'/result.json'])
    factorial(f,g,external,stock,panel,parent=parent)  # Includes both independent endpoints.
    ids = array(panel/'targets.npy', read(panel/'seal.json',SEAL)['targets'])
    r = json.loads((f/'result.json').read_text())
    mixed = evaluate(f,'101',r['pins']['101'],ids)[0]
    controls = dict(stock=evaluate(f,'111',r['pins']['111'],ids)[0],
                    external=evaluate(external,'q4',read(external/'result.json',QREC['A'])['output'],ids)[0],
                    same_backend=evaluate(g,'graph',pins[g.name+'/graph.npz'],ids)[0])
    return dict(ppl={k:float(np.exp(v[:,16:].mean())) for k,v in dict(mixed=mixed,**controls).items()},
                paired={k:contrast(mixed,v) for k,v in controls.items()})


def traffic(b):
    layout = payload(12)
    rest = layout['gate']+layout['down']
    leaves = 32*(60+12)*PAYLOAD
    count = 32*14336*4096
    q2, q4 = (count//256*n for n in (84,144))
    result = {}
    sources = [(2,0,'v4-parent-evidence-v1','reuse-dma-overlap-a-2-1','mistral-v4-parent-overlap.sha256')]
    sources.extend((4,i,'v4-service-profile-r1',f'history-r{i}-service-plain-4-1',
                    'mistral-v4-service-profile.sha256') for i in (16,48))
    for gib, row, directory, run, manifest in sources:
        key = run+'/data/result.json'
        r = json.loads(verified(b/directory/key, ledger(manifest)[key]).read_text())
        scope(r)
        expected = {2:369793536,4:2084683776}[gib]
        if (r['gib']!=gib or r['pool']!={'gpu':1027604480,'ram':expected} or
                (r['frame_bytes'],r['index_bytes'])!=(256757760,32256) or
                len(r['steps'])!=({2:22,4:64}[gib])):
            raise ValueError('changed placement or observation count')
        guest = [s['proc'] for s in r['steps'][16:]]
        target = sum(guest)//len(guest)  # largest affordable integer floor <= observed mean
        cap = expected + r['frame_bytes'] + r['index_bytes']
        costs = {k:price(n,rest,leaves,cap,target) for k,n in [('q4',q4),('q2',q2)]}
        ceiling = costs['q4']['up_ceiling']
        result[f'{gib}GiB-row{row}'] = dict(capacity=cap, mean_stock_guest=sum(guest)/len(guest),
                warm_steps=len(guest), up_ceiling_bpw=8*ceiling/count,
                max_q4_layers_over_q2=min(32,(ceiling-q2)//((q4-q2)//32)), costs=costs)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build',type=Path)
    args = parser.parse_args()
    name = 'mistral-q2-up-calibration.json'
    pins = ledger('mistral-up-envelope.sha256')
    raw = json.loads(verified(LEDGERS/name,pins[name]).read_text())
    for arm in ('q4','up2'):
        for filename, digest in raw['arms'][arm]['sha256'].items():
            if pins[f'{arm}/{filename}']!=digest:
                raise ValueError('raw and reduced score receipts disagree')
    print(json.dumps(dict(calibration=calibration(args.build,raw), panel_A=quality(args.build),
                          guest_bounds=traffic(args.build)),indent=2,sort_keys=True,allow_nan=False))
