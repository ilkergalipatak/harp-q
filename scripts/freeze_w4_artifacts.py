"""Verify the entire approved B1 candidate set before permitting held-out model scoring."""
import argparse
import json
import math
from pathlib import Path
import subprocess

from run_model_pilot import source_commit, write_json
import numpy as np
import torch
from safetensors.torch import load_file

from harpq.integrity import sha256_file
from harpq.w4_artifacts import artifact_plan, inspect_packs, snapshot_files, validate_pair
from harpq.w4_protocol import SEEDS, UPSTREAM_COMMIT, UPSTREAM_HASHES, token_hash
from w4_inputs import read_protocol


def read(path):
    return json.loads(path.read_text())


def dense_snapshot(folder, info, expected):
    if [(e['name'],e['shape']) for e in info['matrices']] != [(e['name'],e['shape']) for e in expected]:
        raise ValueError('dense projection geometry/coverage mismatch')
    files = ['inventory.json']
    for index, entry in enumerate(info['matrices']):
        if entry['file'] != f'matrix-{index:03d}.safetensors':
            raise ValueError('unexpected dense filename')
        path = folder/entry['file']
        if sha256_file(path) != entry['sha256'] or path.stat().st_size != entry['bytes']:
            raise ValueError('dense weight hash/size mismatch')
        tensors = load_file(path, device='cpu')
        if (set(tensors) != {'weight'} or list(tensors['weight'].shape) != entry['shape']
                or tensors['weight'].dtype != torch.float16 or not torch.isfinite(tensors['weight']).all()):
            raise ValueError('invalid dense tensor')
        files.append(entry['file'])
    return dict(snapshot=snapshot_files(folder, files), storage=None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'old', 'c1', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    commit = source_commit()
    torch.set_num_threads(8)
    protocol = a.root/'protocol'
    info, arrays = read_protocol(protocol, a.old, a.c1)
    protocol_sha = sha256_file(protocol/'protocol.json')
    folders = dict(legacy=a.old/'prepared', c1diag=a.c1/'diagonal', grid_rtn4=a.root/'grid_rtn4')
    for seed in SEEDS:
        folders[f'harpq-{seed}'] = a.root/f'harpq-{seed}'
        folders[f'gptq4-{seed}'] = a.root/f'gptq4-{seed}'
    # Read ALL completion markers before expensive validation; never freeze a partial set.
    inventories = {name:read(folder/'inventory.json') for name,folder in folders.items()}
    old = inventories['legacy']
    names = [e['name'] for e in old['matrices']]
    if len(names) != 154 or len(set(names)) != 154:
        raise ValueError('expected all154 TinyLlama projections')
    if inventories['c1diag']['collection_sha256'] != sha256_file(a.c1/'collection'/'collection.json'):
        raise ValueError('C1 anchor provenance changed')
    evidence = dict(protocol=snapshot_files(protocol, ['protocol.json', 'tokens.npz']))
    for seed in SEEDS:
        collection = a.root/f'collection-{seed}'
        c = read(collection/'collection.json')
        validate_pair(seed=seed, names=names, protocol_sha256=protocol_sha,
            calibration_sha256=token_hash(arrays[f'calibration_{seed}']),
            collection_sha256=sha256_file(collection/'collection.json'), collection=c,
            harpq=inventories[f'harpq-{seed}'], gptq=inventories[f'gptq4-{seed}'])
        if c['model_asset_sha256'] != info['model_asset_sha256'] or c['split_sha256'] != info['split_sha256']:
            raise ValueError('calibration asset mismatch')
        if sha256_file(collection/'tokens.npz') != c['tokens_sha256']:
            raise ValueError('collection token archive changed')
        with np.load(collection/'tokens.npz', allow_pickle=False) as data:
            np.testing.assert_array_equal(data['calibration'], arrays[f'calibration_{seed}'])
        files = ['collection.json', 'tokens.npz']
        for index, entry in enumerate(c['entries']):
            if entry['file'] != f'input-{index:03d}.npz' or sha256_file(collection/entry['file']) != entry['sha256']:
                raise ValueError('teacher statistics changed')
            files.append(entry['file'])
        evidence[f'collection-{seed}'] = snapshot_files(collection, files)
        native = a.root/f'native-{seed}'
        proof = read(native/'result.json')
        pairs = {(row['matrix'],row['prefix']) for row in proof['checks']}
        if (proof['candidate_inventory_sha256'] != sha256_file(folders[f'harpq-{seed}']/'inventory.json')
                or pairs != {(names[i],p) for i in (0,6) for p in range(1,5)} or len(proof['checks']) != 8
                or any(not math.isfinite(row['max_abs']) or row['max_abs'] < 0 for row in proof['checks'])):
            raise ValueError('incomplete/mismatched native prefix proof')
        evidence[f'native-{seed}'] = snapshot_files(native, ['result.json', 'probe-0.json', 'probe-6.json'])
    grid = inventories['grid_rtn4']
    if (grid['condition'] != 'grid_rtn4' or grid['seed'] is not None
            or grid['protocol_sha256'] != protocol_sha or grid['calibration_ids_sha256'] is not None
            or grid['true_sequential'] is not False or grid['physical_w4_bytes'] is not None
            or grid['grid_calculation_dtype'] != 'float32' or grid['weight_dtype'] != 'float16'
            or grid['settings'] != dict(bits=4, groupsize=128, perchannel=True, sym=False, mse=False)
            or grid['upstream'] != dict(commit=UPSTREAM_COMMIT, sha256=UPSTREAM_HASHES)):
        raise ValueError('invalid grid RTN provenance')
    upstream = a.root/'gptq'
    if (subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip() != UPSTREAM_COMMIT
            or subprocess.check_output(['git','-C',str(upstream),'status','--porcelain'],text=True).strip()
            or any(sha256_file(upstream/name) != digest for name,digest in UPSTREAM_HASHES.items())):
        raise ValueError('upstream source changed')
    evidence['upstream'] = snapshot_files(upstream, UPSTREAM_HASHES)
    artifacts = {}
    for name, folder in folders.items():
        dense = name == 'grid_rtn4' or name.startswith('gptq4-')
        artifacts[name] = (dense_snapshot(folder, inventories[name], old['matrices']) if dense else
                           inspect_packs(folder, old['matrices']))
        if dense and inventories[name]['runtime_parameter_bytes'] != old['total_fp16_parameter_bytes']:
            raise ValueError('dense model parameter count mismatch')
        print(json.dumps(dict(verified=name, matrices=len(names))), flush=True)
    write_json(a.output, dict(schema='harpq-w4-artifact-set-v1', source_commit=commit,
        protocol_sha256=protocol_sha, tokens_sha256=info['tokens_sha256'],
        old=str(a.old.resolve()), c1=str(a.c1.resolve()), root=str(a.root.resolve()),
        plan=artifact_plan(), artifacts=artifacts, evidence=evidence,
        model_parameter_bytes=old['total_fp16_parameter_bytes'],
        unquantized_parameter_bytes=old['unquantized_parameter_bytes']))
    print('Frozen: all candidates verified; no held-out model scoring performed', flush=True)


if __name__ == '__main__':
    main()
