"""Private C2 NPZ/JSON artifacts; no production container or native compatibility."""
import json
from pathlib import Path
import re

import numpy as np

from .integrity import sha256_file, verify_sha256_file
from .representation_diagnostic import CONDITIONS, DiagnosticPair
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
