"""Independently check paired C1 evidence; never choose a favorable split or prefix."""
import argparse
import hashlib
import json
import math
from pathlib import Path

CONDITIONS = ('fp16','legacy2','rtn4','joint2','diag1','diag2','diag3','diag4')
SPLITS = ('validation','fresh_test')


def check_quality(q):
    windows = q['window_nll_sum_count']
    if len(windows) != 8 or any(n != 512 or not math.isfinite(v) or v < 0 for v,n in windows):
        raise ValueError('expected eight finite 512-target windows')
    total = math.fsum(v for v,_ in windows)
    expected = dict(target_tokens=4096,nll_sum=total,mean_nll=total/4096,
                    perplexity=math.exp(total/4096))
    for key,value in expected.items():
        if not math.isclose(q[key],value,rel_tol=1e-12,abs_tol=1e-12):
            raise ValueError(f'inconsistent quality field: {key}')
    return expected['perplexity']


def summarize(results):
    if set(results) != set(CONDITIONS):
        raise ValueError('all eight predeclared conditions required')
    reference = results['fp16']
    for condition,r in results.items():
        if r['condition'] != condition or set(r['quality']) != set(SPLITS):
            raise ValueError('condition or split mismatch')
        for key in ('source_commit','collection_sha256','tokens_sha256','settings','model_parameter_bytes'):
            if r[key] != reference[key]:
                raise ValueError(f'unpaired evidence: {key}')
        if (r['native_harpq_execution'] is not False or r['ssd_bytes_per_token'] is not None
                or r['h2d_bytes_per_token'] is not None):
            raise ValueError('unexpected native/offload claim')
    splits = {}
    for split in SPLITS:
        ppl = {c:check_quality(results[c]['quality'][split]) for c in CONDITIONS}
        splits[split] = dict(perplexity=ppl,
            diag2_relative_improvement=1-ppl['diag2']/ppl['legacy2'],
            diag2_vs_joint_ratio=ppl['diag2']/ppl['joint2'],
            diag2_vs_rtn_ratio=ppl['diag2']/ppl['rtn4'],
            four_bit_pass=ppl['diag2'] <= .95*ppl['legacy2'],
            high_prefix_pass=ppl['diag4'] <= 1.05*ppl['fp16'])
    return dict(splits=splits,quality_gate_pass=all(
        s['four_bit_pass'] and s['high_prefix_pass'] for s in splits.values()))


def read_json(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--legacy-inventory',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a = p.parse_args()
    paths = {c:a.root/f'result-{c}'/'result.json' for c in CONDITIONS}
    results = {c:read_json(path) for c,path in paths.items()}
    report = summarize(results)
    collection = sha(a.root/'collection'/'collection.json')
    tokens = sha(a.root/'collection'/'tokens.npz')
    if collection != results['fp16']['collection_sha256'] or tokens != results['fp16']['tokens_sha256']:
        raise ValueError('evaluation input provenance mismatch')
    old = read_json(a.legacy_inventory)
    if results['legacy2']['inventory_sha256'] != sha(a.legacy_inventory):
        raise ValueError('legacy inventory mismatch')
    report['physical_and_logical_sizes_identical'] = True
    for method,conditions in (('joint',('joint2',)),('diagonal',('diag1','diag2','diag3','diag4'))):
        path = a.root/method/'inventory.json'
        info = read_json(path)
        if info['collection_sha256'] != collection or len(info['matrices']) != len(old['matrices']):
            raise ValueError('candidate preparation provenance mismatch')
        for c in conditions:
            if results[c]['inventory_sha256'] != sha(path):
                raise ValueError('candidate inventory mismatch')
        for before,after in zip(old['matrices'],info['matrices']):
            if before['name'] != after['name'] or before['shape'] != after['shape']:
                raise ValueError('matrix pairing mismatch')
            for prefix in range(4):
                for field in ('selected_pack_bytes','selected_logical_bytes'):
                    if before['storage'][prefix][field] != after['storage'][prefix][field]:
                        raise ValueError('changed encoded or physical packet budget')
    report['overall_gate_pass'] = report['quality_gate_pass']
    report['result_sha256'] = {c:sha(path) for c,path in paths.items()}
    with a.output.open('x') as stream:
        json.dump(report,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write('\n')
    print(json.dumps(report,indent=2,sort_keys=True))


if __name__ == '__main__':
    main()
