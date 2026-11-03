import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from harpq.integrity import sha256_file
from harpq.representation_diagnostic import DiagnosticPair, fit_pair
from harpq.representation_artifacts import read_pair, write_pair
from harpq.chunk_container import ChunkContainerError, ChunkedContainerReader, write_chunked_container

MATRIX = 'model.layers.0.self_attn.q_proj'
PROVENANCE = dict(source_commit='a'*40, weights_sha256='b'*64,
                  moments_sha256='c'*64, protocol_sha256='d'*64)


class RepresentationArtifactTests(unittest.TestCase):
    def test_all_conditions_round_trip_and_cannot_enter_v2(self):
        with tempfile.TemporaryDirectory() as tmp:
            for condition in ('A05','A10','S05','S10'):
                pair = fit_pair(np.arange(6).reshape(2,3)*.01, condition)
                path = Path(tmp)/condition
                record = write_pair(path, pair, matrix=MATRIX, provenance=PROVENANCE)
                restored = read_pair(path, expected_sha256=sha256_file(path/'diagnostic.json'),
                                     matrix=MATRIX, condition=condition, provenance=PROVENANCE)
                self.assertEqual(record, json.loads((path/'diagnostic.json').read_text()))
                self.assertTrue(record['diagnostic_only'])
                for field in ('indices','scales','fit_trace'):
                    self.assertEqual(getattr(pair,field).tobytes(), getattr(restored,field).tobytes())
                for prefix in (1,2):
                    self.assertEqual(pair.decode(prefix).tobytes(),restored.decode(prefix).tobytes())
                with self.assertRaisesRegex(ChunkContainerError, 'ProgressiveQuantizedMatrix'):
                    write_chunked_container(Path(tmp)/(condition+'-v2'), {MATRIX:pair})
                with self.assertRaises((ValueError,OSError)):
                    ChunkedContainerReader(path)
                with self.assertRaises(FileExistsError):
                    write_pair(path,pair,matrix=MATRIX,provenance=PROVENANCE)

    def test_metadata_mutations_and_external_identity_mismatch_rejected(self):
        pair = fit_pair(np.ones((1,3))*.1, 'S05')
        mutations = dict(schema='harpq-container', diagnostic_only=False, grid='A', base_weight=1.,
                         levels=[-2,-1,0,1], file='../outside.npz', matrix='wrong',
                         tile_shape=[64,128], group_size=128., condition='S10',
                         original_shape=[1.,3], extra='unexpected')
        with tempfile.TemporaryDirectory() as tmp:
            for field, value in mutations.items():
                path = Path(tmp)/field
                record = write_pair(path,pair,matrix=MATRIX,provenance=PROVENANCE)
                record[field] = value
                (path/'diagnostic.json').write_text(json.dumps(record))
                with self.assertRaises((ValueError,TypeError)):
                    read_pair(path,expected_sha256=sha256_file(path/'diagnostic.json'),
                              matrix=MATRIX,condition='S05',provenance=PROVENANCE)
            path = Path(tmp)/'identity'
            write_pair(path,pair,matrix=MATRIX,provenance=PROVENANCE)
            for overrides in (dict(expected_sha256='0'*64), dict(matrix='other'),
                              dict(condition='A05'), dict(provenance=PROVENANCE|{'weights_sha256':'e'*64})):
                kwargs = dict(expected_sha256=sha256_file(path/'diagnostic.json'),
                              matrix=MATRIX,condition='S05',provenance=PROVENANCE)|overrides
                with self.assertRaises(ValueError):
                    read_pair(path,**kwargs)

    def test_payload_corruption_invalid_arrays_and_escape_rejected(self):
        pair = fit_pair(np.ones((1,3))*.1, 'A10')
        with tempfile.TemporaryDirectory() as tmp:
            for mutation in ('checksum','dtype','range','scale','missing','symlink'):
                path = Path(tmp)/mutation
                record = write_pair(path,pair,matrix=MATRIX,provenance=PROVENANCE)
                arrays = {k:getattr(pair,k).copy() for k in ('indices','scales','fit_trace')}
                if mutation == 'checksum':
                    with (path/'arrays.npz').open('ab') as stream:
                        stream.write(b'corrupt')
                elif mutation == 'symlink':
                    outside = Path(tmp)/'outside.npz'
                    (path/'arrays.npz').rename(outside)
                    (path/'arrays.npz').symlink_to(outside)
                else:
                    if mutation == 'dtype': arrays['indices'] = arrays['indices'].astype(np.int8)
                    if mutation == 'range': arrays['indices'][0,0,0] = 4
                    if mutation == 'scale': arrays['scales'][0,0] = np.nan
                    if mutation == 'missing': del arrays['fit_trace']
                    np.savez(path/'arrays.npz', **arrays)
                    record['sha256'] = sha256_file(path/'arrays.npz')
                    (path/'diagnostic.json').write_text(json.dumps(record))
                with self.assertRaises(ValueError):
                    read_pair(path,expected_sha256=sha256_file(path/'diagnostic.json'),
                              matrix=MATRIX,condition='A10',provenance=PROVENANCE)

    def test_boundary_owns_arrays_and_rejects_bad_provenance_before_creation(self):
        original = fit_pair(np.zeros((1,2)), 'S05')
        indices, scales, trace = original.indices.copy(), original.scales.copy(), original.fit_trace.copy()
        pair = DiagnosticPair('S05',(1,2),indices,scales,trace)
        indices[:] = 0; scales[:] = 1; trace[:] = 3
        self.assertEqual(pair.decode(2).sum(),0)
        self.assertEqual(pair.fit_trace.sum(),0)
        self.assertFalse(np.array_equal(pair.indices,indices))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'bad'
            for provenance in ({}, PROVENANCE|{'source_commit':'not-a-commit'}):
                with self.assertRaises(ValueError):
                    write_pair(path,pair,matrix=MATRIX,provenance=provenance)
                self.assertFalse(path.exists())


if __name__ == '__main__':
    unittest.main()
