"""Private C2 NPZ/JSON artifacts; no production container or native compatibility."""
import json
from pathlib import Path
import re

import numpy as np

from .integrity import sha256_file, verify_sha256_file
from .representation_diagnostic import CONDITIONS, DiagnosticPair
from .representation_protocol import _record, matrix_names
from .w4_artifacts import verify_files


def _wire(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _metadata(pair, matrix, provenance):
    if not isinstance(pair, DiagnosticPair):
        raise TypeError('DiagnosticPair required; production matrices forbidden')
    if not isinstance(matrix, str) or not re.fullmatch(r'[A-Za-z0-9_.]{1,512}', matrix):
        raise ValueError('invalid diagnostic matrix identity')
    sizes = dict(source_commit=40, weights_sha256=64, moments_sha256=64, protocol_sha256=64)
    if not isinstance(provenance, dict) or set(provenance) != set(sizes) or any(
            not isinstance(provenance[k], str) or not re.fullmatch('[0-9a-f]{%d}' % n, provenance[k])
            for k,n in sizes.items()):
        raise ValueError('complete diagnostic provenance hashes required')
    grid, lam = CONDITIONS[pair.condition]
    return dict(schema='harpq-representation-diagnostic-v1', diagnostic_only=True,
        matrix=matrix, condition=pair.condition, grid=grid, base_weight=lam,
        levels=(np.arange(4)-(2 if grid=='A' else 1.5)).tolist(),
        original_shape=[int(v) for v in pair.original_shape], tile_shape=[128,128],
        group_size=128, stage_count=2, indices_encoding='uint8_level_indices_not_packed',
        scale_dtype='float16', decode_dtype='float32', provenance=dict(provenance), file='arrays.npz')


def write_pair(folder, pair, *, matrix, provenance):
    """Create a new diagnostic directory; publish completion JSON last, never overwrite."""
    record = _metadata(pair, matrix, provenance)
    folder = Path(folder)
    folder.mkdir()
    with (folder/'arrays.npz').open('xb') as stream:
        np.savez(stream, indices=pair.indices, scales=pair.scales, fit_trace=pair.fit_trace)
    record['sha256'] = sha256_file(folder/'arrays.npz')
    with (folder/'diagnostic.json').open('x') as stream:
        stream.write(_wire(record)+'\n')
    return record


def read_pair(folder, *, expected_sha256, matrix, condition, provenance):
    """Verify externally pinned metadata and payload, then enforce expected identity.

    All paths are fixed, and the existing snapshot verifier rejects escaping symlinks.
    Expected provenance comes from the frozen protocol/catalog, not this artifact itself.
    """
    folder = Path(folder).resolve()
    metadata = folder/'diagnostic.json'
    verify_sha256_file(metadata, expected_sha256)
    record = json.loads(metadata.read_text())
    if (not isinstance(record, dict) or record.get('file') != 'arrays.npz'
            or not isinstance(record.get('sha256'), str)
            or not re.fullmatch('[0-9a-f]{64}', record['sha256'])):
        raise ValueError('invalid diagnostic payload binding')
    snapshot = dict(root=str(folder), files={'diagnostic.json':expected_sha256,
                                            'arrays.npz':record['sha256']})
    verify_files(snapshot)
    with np.load(folder/'arrays.npz', allow_pickle=False) as data:
        if len(data.files) != 3 or set(data.files) != {'indices','scales','fit_trace'}:
            raise ValueError('incomplete diagnostic arrays')
        pair = DiagnosticPair(record.get('condition'), tuple(record.get('original_shape', ())),
                              data['indices'], data['scales'], data['fit_trace'])
    expected = _metadata(pair, matrix, provenance)|{'sha256':record['sha256']}
    if pair.condition != condition or _wire(record) != _wire(expected):
        raise ValueError('diagnostic metadata/identity mismatch')
    verify_files(snapshot)
    return pair


def read_prepared(path, expected_sha256, *, verify_payloads=True):
    """Read a pinned complete experiment; metadata-only mode is for small evidence mirrors.

    Even metadata-only mode verifies the protocol and all84 pair metadata files. It does
    not attest to NPZ/model payloads. The CUDA caller separately verifies model_snapshot.
    """
    path = Path(path)
    verify_sha256_file(path,expected_sha256)
    catalog = json.loads(path.read_text())
    if (catalog.get('schema') != 'harpq-representation-catalog-v1' or
            catalog.get('diagnostic_only') is not True or
            [m['name'] for m in catalog['matrices']] != matrix_names()):
        raise ValueError('complete C2 catalog required')
    verify_sha256_file(path.parent/'protocol.json',catalog['protocol_sha256'])
    protocol = json.loads((path.parent/'protocol.json').read_text())
    expected = _record(protocol['train_token_count'],protocol['calibration_blocks'],
                       protocol['identity'],protocol['probe_token_sha256'])
    if (_wire(protocol) != _wire(expected) or
            catalog['source_commit'] != protocol['identity']['source_commit']):
        raise ValueError('frozen protocol/source mismatch')
    files = catalog['snapshot']['files']
    names = {'protocol.json','probe-tokens.npz'}
    if files.get('protocol.json') != catalog['protocol_sha256']:
        raise ValueError('protocol snapshot mismatch')
    for i,entry in enumerate(catalog['matrices']):
        ref = f'matrix-{i:03d}/reference.npz'
        if (entry.get('a05_exact_parity') is not True or set(entry['pairs']) != set(CONDITIONS)
                or entry['reference_file'] != ref or files.get(ref) != entry['reference_sha256']
                or entry['provenance']['protocol_sha256'] != catalog['protocol_sha256']
                or entry['provenance']['source_commit'] != catalog['source_commit']):
            raise ValueError('incomplete/misbound prepared matrix')
        names.add(ref)
        for condition,binding in entry['pairs'].items():
            folder = f'matrix-{i:03d}/{condition}'
            metadata,payload = folder+'/diagnostic.json',folder+'/arrays.npz'
            if binding['folder'] != folder or files.get(metadata) != binding['metadata_sha256']:
                raise ValueError('misbound diagnostic pair')
            verify_sha256_file(path.parent/metadata,binding['metadata_sha256'])
            pair = json.loads((path.parent/metadata).read_text())
            if (pair['sha256'] != files.get(payload) or pair['condition'] != condition or
                    pair['matrix'] != entry['name'] or pair['provenance'] != entry['provenance']):
                raise ValueError('pair/catalog identity mismatch')
            names.update((metadata,payload))
    if set(files) != names:
        raise ValueError('incomplete/unexpected prepared file coverage')
    if verify_payloads:
        if Path(catalog['snapshot']['root']).resolve() != path.parent.resolve():
            raise ValueError('payload verification requires the original prepared root')
        verify_files(catalog['snapshot'])
    verify_sha256_file(path,expected_sha256)
    return catalog,protocol


def read_probe(path, expected_sha256, prepared_hash, protocol_hash, protocol, *, verify_payloads=True):
    """Bind a complete teacher collection to the fixed experiment; optionally rehash NPZs."""
    path = Path(path)
    verify_sha256_file(path,expected_sha256)
    record = json.loads(path.read_text())
    if (record.get('schema') != 'harpq-representation-probe-v1' or
            record.get('prepared_sha256') != prepared_hash or
            record.get('protocol_sha256') != protocol_hash or
            record.get('probe_token_sha256') != protocol['probe_token_sha256'] or
            record.get('sample_rows') != protocol['sample_rows'] or
            record.get('teacher') != protocol['teacher'] or
            record.get('backend') != 'torch_dense_fp16_teacher' or
            not re.fullmatch('[0-9a-f]{40}',record.get('source_commit','')) or
            [e['name'] for e in record['entries']] != matrix_names()):
        raise ValueError('probe identity/coverage mismatch')
    files = {}
    for i,entry in enumerate(record['entries']):
        if (entry['file'] != f'input-{i:03d}.npz' or entry['observed_tokens'] != 32768 or
                entry['sampled_tokens'] != 256 or not re.fullmatch('[0-9a-f]{64}',entry['sha256'])):
            raise ValueError('invalid probe payload binding')
        files[entry['file']] = entry['sha256']
    if verify_payloads:
        verify_files(dict(root=str(path.parent.resolve()),files=files))
    verify_sha256_file(path,expected_sha256)
    return record
