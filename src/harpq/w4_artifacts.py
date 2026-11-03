"""B1 artifact identity/binding checks, independent of torch and model execution."""
import json
from pathlib import Path

import numpy as np

from .chunk_container import ChunkedContainerReader
from .integrity import sha256_file
from .model_pilot import load_prefix, storage_bytes
from .w4_protocol import SEEDS, GPTQ_SETTINGS, UPSTREAM_COMMIT, UPSTREAM_HASHES


def artifact_plan():
    plan = {name: dict(artifact=None, prefix=None) for name in ('fp16', 'rtn4')}
    plan.update(legacy2=dict(artifact='legacy', prefix=2),
                c1diag2=dict(artifact='c1diag', prefix=2),
                grid_rtn4=dict(artifact='grid_rtn4', prefix=None))
    for seed in SEEDS:
        for p in range(1, 5):
            plan[f'harpq{p}_{seed}'] = dict(artifact=f'harpq-{seed}', prefix=p)
        plan[f'gptq4_{seed}'] = dict(artifact=f'gptq4-{seed}', prefix=None)
    return plan


def validate_plan(plan):
    if plan != artifact_plan():
        raise ValueError('B1 condition/prefix bindings differ from the frozen protocol')


def validate_pair(*, seed, names, protocol_sha256, calibration_sha256,
                  collection_sha256, collection, harpq, gptq):
    """Reject incomplete or unequal-budget pairs before any held-out scoring."""
    if seed not in SEEDS or not names or len(names) != len(set(names)):
        raise ValueError('invalid seed/projection contract')
    for record in (collection, gptq):
        if (record['seed'] != seed or record['protocol_sha256'] != protocol_sha256
                or record['calibration_ids_sha256'] != calibration_sha256):
            raise ValueError('mismatched calibration seed/protocol/tokens')
    if (harpq['method'] != 'diagonal' or harpq['collection_sha256'] != collection_sha256
            or [e['name'] for e in collection['entries']] != names):
        raise ValueError('mismatched teacher/HARP-Q provenance')
    if any(e['observed_tokens'] != 65536 or e['sampled_tokens'] != 256 for e in collection['entries']):
        raise ValueError('incomplete teacher token coverage')
    for record in (harpq, gptq):
        if [e['name'] for e in record['matrices']] != names:
            raise ValueError('incomplete or reordered projection coverage')
    if (gptq['condition'] != 'gptq4' or gptq['calibration_coverage'] != dict.fromkeys(names, 65536)
            or gptq['settings'] != GPTQ_SETTINGS or gptq['true_sequential'] is not True
            or gptq['unquantized_replay_max_abs'] != 0.0
            or gptq['upstream'] != dict(commit=UPSTREAM_COMMIT, sha256=UPSTREAM_HASHES)
            or gptq['grid_calculation_dtype'] != 'float32' or gptq['weight_dtype'] != 'float16'
            or gptq['physical_w4_bytes'] is not None
            or gptq['artifact_encoding'] != 'dense_fp16_replay_not_compressed'):
        raise ValueError('invalid GPTQ provenance/coverage/numerical contract')


def _inside(root, name):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('artifact file escapes its root')
    path = root/relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('artifact symlink escapes its root')
    return path


def snapshot_files(root, names):
    """Record explicit files only; a snapshot is evidence, not a write lock."""
    root = Path(root).resolve()
    names = list(names)
    if not names or len(names) != len(set(names)):
        raise ValueError('nonempty unique artifact paths required')
    return dict(root=str(root), files={name: sha256_file(_inside(root, name)) for name in sorted(names)})


def verify_files(snapshot):
    root = Path(snapshot['root'])
    if not root.is_absolute() or not snapshot['files']:
        raise ValueError('invalid artifact snapshot')
    for name, digest in snapshot['files'].items():
        if sha256_file(_inside(root, name)) != digest:
            raise ValueError(f'changed artifact file: {name}')


def inspect_packs(root, expected_matrices):
    """Decode/check all prefixes and freeze actual files; never calculate model quality."""
    root = Path(root)
    info = json.loads((root/'inventory.json').read_text())
    matrices = info['matrices']
    if [(e['name'], e['shape']) for e in matrices] != [
            (e['name'], e['shape']) for e in expected_matrices]:
        raise ValueError('pack projection geometry/coverage mismatch')
    files, maxima, totals = ['inventory.json'], [], None
    for index, (entry, old) in enumerate(zip(matrices, expected_matrices)):
        if entry['folder'] != f'matrix-{index:03d}':
            raise ValueError('unexpected matrix folder')
        folder = root/entry['folder']
        with ChunkedContainerReader(folder) as reader:
            files.extend(f"{entry['folder']}/{name}" for name in
                         ['manifest.json', 'index.bin', *(p['name'] for p in reader.manifest['packs'])])
        current, peak = [], []
        for prefix in range(1, 5):
            storage = storage_bytes(folder, prefix)
            if storage != entry['storage'][prefix-1] or any(storage[k] != old['storage'][prefix-1][k]
                    for k in ('selected_pack_bytes', 'selected_logical_bytes')):
                raise ValueError('physical/logical pack budget or stored accounting mismatch')
            decoded = load_prefix(folder, entry['name'], prefix)
            if list(decoded.shape) != entry['shape'] or not np.isfinite(decoded).all():
                raise ValueError('invalid reconstructed prefix')
            if np.max(np.abs(decoded)) > np.finfo(np.float16).max:
                raise ValueError('prefix would overflow FP16 replay weights')
            current.append(storage)
            peak.append(float(np.max(np.abs(decoded))))
        maxima.append(peak)
        if totals is None:
            totals = current
        else:
            totals = [{k: a[k]+b[k] for k in a} for a,b in zip(totals,current)]
    if totals is None:
        raise ValueError('no packed matrices')
    return dict(snapshot=snapshot_files(root, files), storage=totals, matrix_max_abs=maxima)
