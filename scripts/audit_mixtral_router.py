"""Join attention interventions to pinned full-block outputs and expert read witnesses."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_mixtral_panel import PANEL, read_arm
from harpq.checkpoint_block import ATTN, MOE, checkpoint_calls
from harpq.integrity import sha256_file
from harpq.mixtral_plan import FIRST_SHA
from harpq.router_changes import classify, compare_window
from mixtral_panel_inputs import LIB, RECEIPT, load_panel

PROOF = '2e28ccdd4a0b0113f2380aa89518f3b77fad1611f9c2bdb3ff71c1647b98d64b'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_endpoint(z, pairs, full_z, full_pairs):
    require(z.shape == full_z.shape == (16,4,8) and pairs.shape == full_pairs.shape == (16,4,2)
            and np.array_equal(pairs,full_pairs), 'ordered endpoint mismatch')
    err = float(np.max(np.abs(z-full_z)))
    require(err < 1e-4, 'endpoint logit mismatch')
    return err


def route_arrays(arm):
    return tuple(np.stack([v[k] for v,_ in arm]) for k in ('router','top2'))


def sets_match(x,y):
    return (np.sort(x,axis=-1) == np.sort(y,axis=-1)).all(-1)


def projection_effects(data,p):
    source = data['source_ids']
    changed = ~sets_match(source,data[f'p{p}m15_ids'])
    out = {}
    for mask in range(16):
        ids = data[f'p{p}m{mask}_ids'] if mask else source
        match = sets_match(source,ids)
        out[mask] = dict(changed=int((~match).sum()),recovered=int((changed & match).sum()),
                         newly_changed=int((~changed & ~match).sum()))
    return out


def show(ids):
    return ','.join(map(str,ids)) or '-'


def window_row(p,i,j,source,actual,step,sealed):
    require(step['routes'] == actual.tolist() and
            [(v['name'],v['rows']) for v in step['calls']] == checkpoint_calls(actual.tolist()),
            'trace calls disagree with selected rows')
    by_id = Counter()
    for v in step['calls']:
        if v['name'] not in ATTN:
            e = int(v['name'].removeprefix(MOE+'experts.').split('.')[0])
            require(v['ssd_physical'] > 0, 'missing direct expert payload')
            by_id[e] += v['ssd_physical']
    added,lost = compare_window(source,actual,by_id)
    require(sum(by_id.values()) == sealed['expert_bytes'] and len(set(by_id.values())) == 1,
            'expert payload differs from sealed trace or equal-size expert geometry')
    return dict(bits=2*p,case=f'c{i:02}',phase=('prefill','decode')[j],
                bf16_union=show(sorted(set(source.ravel()))),read_union=show(sorted(by_id)),
                added=show(added),lost=show(lost),actual_expert_bytes=sum(by_id.values()))


def write_rows(path,rows):
    with path.open('x',newline='') as f:
        t = csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        t.writeheader()
        t.writerows(rows)


def audit(a):
    root = a.panel/'results'
    ids,_ = load_panel(a.panel/'inputs',PANEL,a.ids)
    receipt = json.loads((a.capture/'capture.json').read_bytes())
    npz = a.capture/'capture.npz'
    expected = dict(panel=PANEL,receipt=RECEIPT,shard=FIRST_SHA,lib=LIB,mask_order='qkvo',
                    bf16_groups=[3,1],control_groups=[4],device='NVIDIA GeForce RTX 4090',tf32=False)
    require(all(receipt[k] == v for k,v in expected.items()) and sha256_file(npz) == receipt['capture'],
            'wrong capture or protocol')
    proof = a.panel/'panel-audit.json'
    require(sha256_file(proof) == PROOF,'wrong prior file-read evidence')
    sealed = json.loads(proof.read_bytes())['prefixes']
    positions, windows = [], []
    with np.load(npz,allow_pickle=False) as d:
        bf, pair = d['bf16_z'], d['bf16_ids']
        src, src_ids = d['source_z'], d['source_ids']
        err0 = verify_endpoint(src,src_ids,*route_arrays(read_arm(root/'original','original',0)))
        # Count control discrepancies, not a requirement that kernel shapes never affect ties.
        control = lambda x: np.argwhere(~(pair == x).all(-1)).tolist()
        report = dict(capture=receipt,source_endpoint_max_abs=err0,read_proof=PROOF,
                      bf16_vs_source_fp32=control(src_ids),bf16_vs_dense_bf16=control(d['bf16_dense_ids']),
                      prefixes={})
        for p in range(1,5):
            evidence = sealed[str(p)]
            require([sha256_file(root/f's{p}.{ext}') for ext in ('direct','sync')] == evidence['traces'],
                    'changed native I/O witness')
            native = read_arm(root/f's{p}','stream',p)
            z,top = route_arrays(native)
            dense = route_arrays(read_arm(root/f'q{p}','oracle',p))
            replay = (d[f'p{p}m15_z'],d[f'p{p}m15_ids'])
            errs = [verify_endpoint(*replay,*ref) for ref in (dense,(z,top))]
            rel,lin = d[f'p{p}_input_rel'],d[f'p{p}_residual']
            require(rel.shape == lin.shape == (16,4) and np.isfinite(rel).all() and
                    np.isfinite(lin).all() and 0 <= lin.min() <= lin.max() < 1e-4, 'bad fixed-gate residual')
            stats = []
            for i,(_,steps) in enumerate(native):
                case = evidence['cases'][i]
                require((case['case'],case['ids'],case['routes']) == (i,ids[i].tolist(),top[i].tolist()),
                        'recorded route differs from sealed evidence')
                for j in range(4):
                    v = classify(bf[i,j],pair[i,j],z[i,j],top[i,j])
                    stats.append(v)
                    positions.append(dict(bits=2*p,case=f'c{i:02}',pos=j,token_id=int(ids[i,j]),
                        bf16=show(pair[i,j]),jit=show(top[i,j]),change=v['change'],added=show(v['added']),
                        lost=show(v['lost']),gap12=v['gap12'],gap23=v['gap23'],delta_inf=v['delta_inf'],
                        source_fp32=show(src_ids[i,j]),bf16_dense=show(d['bf16_dense_ids'][i,j])))
                for j,s in enumerate((slice(0,3),slice(3,4))):
                    windows.append(window_row(p,i,j,pair[i,s],top[i,s],steps[j],case['steps'][j]))
            report['prefixes'][p] = dict(
                counts=dict(Counter(s['change'] for s in stats)),endpoint_max_abs=errs,
                changed_windows={phase:sum(w['bf16_union'] != w['read_union'] for w in windows
                    if w['bits']==2*p and w['phase']==phase) for phase in ('prefill','decode')},
                median_relative_gate_input=float(np.median(rel)),gate_linearity_max_abs=float(lin.max()),
                margin23_median={k:float(np.median([s['gap23'] for s in stats
                    if bool(s['added'])==k])) for k in (False,True) if any(bool(s['added'])==k for s in stats)},
                masks=projection_effects(d,p))
    a.out.mkdir(mode=0o700)
    for key,rows in [('positions',positions),('windows',windows)]:
        path = a.out/(key+'.tsv')
        write_rows(path,rows)
        report[key+'_sha256'] = sha256_file(path)
    with (a.out/'audit.json').open('x') as f:
        json.dump(report,f,sort_keys=True,allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('capture','panel','ids','out'):
        parser.add_argument('--'+key,required=True,type=Path)
    audit(parser.parse_args())
