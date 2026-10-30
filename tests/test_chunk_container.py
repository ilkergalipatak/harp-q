from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from harpq.chunk_container import ChunkContainerError, ChunkedContainerReader, write_chunked_container
from harpq.chunk_runtime import ChunkStop, run_chunked_reference
from harpq.container import ContainerReader, write_container
from harpq.matrix_codec import matrix_to_packets
from harpq.quantization import progressive_matmul, quantize_progressive
from test_chunk_codec import patterned_matrix


class ChunkContainerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(934)
        cls.matrices = {name: quantize_progressive(rng.standard_normal(shape, dtype=np.float32) / 8,
                                                  group_size=32)
                        for name, shape in [('Türkçe/a', (129, 257)), ('z', (3, 129))]}

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='harpq-v2-test-')
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / 'model'
        self.manifest = write_chunked_container(self.path, self.matrices, max_packet_bytes=8192,
                                                metadata={'label': ['Türkçe', None, True]},
                                                matrix_metadata={'z': {'role': 'query'}})

    def rewrite_manifest(self, mutate):
        manifest = json.loads((self.path / 'manifest.json').read_text())
        mutate(manifest)
        (self.path / 'manifest.json').write_text(json.dumps(manifest))

    def rewrite_records(self, mutate):
        with ChunkedContainerReader(self.path) as reader:
            records = [r.to_dict() for r in reader.records]
        mutate(records)
        data = struct.pack('<8sHHI', b'HARPQIDX', 2, 0, len(records))
        for record in records:
            encoded = json.dumps(record).encode()
            data += struct.pack('<I', len(encoded)) + encoded
        (self.path / 'index.bin').write_bytes(data)
        self.rewrite_manifest(lambda m: m.update(packet_count=len(records), index={
            'name': 'index.bin', 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}))

    def run_matrix(self, reader, name, prefix=4):
        x = np.linspace(-0.5, 0.5, self.matrices[name].original_shape[1], dtype=np.float32)
        result = run_chunked_reference(reader.layout(name), x, prefix,
            read_chunk=lambda s, c: reader.read_chunk(name, s, c),
            available=lambda s, c: reader.available(name, s, c))
        return x, result

    def test_writer_is_explicit_versioned_deterministic_and_non_overwriting(self):
        other = self.path.parent / 'other'
        write_chunked_container(other, self.matrices, max_packet_bytes=8192,
                                metadata={'label': ['Türkçe', None, True]},
                                matrix_metadata={'z': {'role': 'query'}})
        for path in self.path.iterdir():
            self.assertEqual(path.read_bytes(), (other / path.name).read_bytes())
        self.assertEqual(self.manifest['format_version'], 2)
        self.assertEqual(struct.unpack('<8sHHI', (self.path / 'index.bin').read_bytes()[:16])[1], 2)
        with self.assertRaises(FileExistsError):
            write_chunked_container(self.path, self.matrices)
        with self.assertRaises(ValueError):
            ContainerReader(self.path)

    def test_real_file_prefixes_metadata_and_extent_accounting(self):
        with ChunkedContainerReader(self.path) as reader:
            self.assertEqual(reader.manifest, self.manifest)
            for name, matrix in self.matrices.items():
                for prefix in range(1, 5):
                    x, result = self.run_matrix(reader, name, prefix)
                    np.testing.assert_allclose(result.output, progressive_matmul(x, matrix, prefix=prefix),
                                               atol=2e-4, rtol=2e-4)
                    self.assertEqual(result.effective_prefix, prefix)
            for record in reader.records:
                self.assertEqual(record.offset % 4096, 0)
                self.assertLessEqual((record.length + 4095) // 4096 * 4096, 8192)

    def test_missing_optional_pack_and_short_indexed_chunk_prefix(self):
        (self.path / 'refine-2.pack').unlink()
        with ChunkedContainerReader(self.path) as reader:
            _, result = self.run_matrix(reader, 'z')
            self.assertEqual((result.effective_prefix, result.stop), (2, ChunkStop.UNAVAILABLE))
        # Drop one chunk's residual suffix, not a dependency of a surviving descendant.
        self.rewrite_records(lambda records: records.__setitem__(slice(None), [r for r in records
            if not (r['metadata']['matrix_id'] == 'z' and r['metadata']['chunk_index'] == 0 and r['stage'] >= 1)]))
        with ChunkedContainerReader(self.path) as reader:
            _, result = self.run_matrix(reader, 'z')
            self.assertEqual(result.effective_prefix, 1)

    def test_optional_crc_failure_is_runtime_rollback_not_sha_bypass(self):
        def corrupt(records):
            record = next(r for r in records if r['stage'] == 1 and
                          r['metadata']['matrix_id'] == 'Türkçe/a' and r['metadata']['chunk_index'] == 2)
            record['crc32c'] ^= 1
        self.rewrite_records(corrupt)
        with ChunkedContainerReader(self.path) as reader:
            _, result = self.run_matrix(reader, 'Türkçe/a')
            _, base = self.run_matrix(reader, 'Türkçe/a', 1)
            np.testing.assert_array_equal(result.output, base.output)
            self.assertEqual((result.effective_prefix, result.discarded_chunks), (1, 2))

    def test_v1_is_not_reinterpreted(self):
        other = self.path.parent / 'v1'
        write_container(other, matrix_to_packets('z', self.matrices['z']))
        with self.assertRaises(ChunkContainerError):
            ChunkedContainerReader(other)

    def test_bad_manifest_versions_types_and_catalog_reject(self):
        original = (self.path / 'manifest.json').read_bytes()
        for mutate in [lambda m: m.update(format_version=True), lambda m: m.update(format_version=1),
                       lambda m: m['matrices'][0].update(padded_shape=[256, 256]),
                       lambda m: m['matrices'][0].update(chunk_tile_columns=1.0),
                       lambda m: m['matrices'].append(dict(m['matrices'][0])),
                       lambda m: m['index'].update(name='../index.bin'),
                       lambda m: m['metadata'].update(bad=float('nan'))]:
            (self.path / 'manifest.json').write_bytes(original)
            self.rewrite_manifest(mutate)
            with self.assertRaises(ChunkContainerError):
                ChunkedContainerReader(self.path)

    def test_symlink_missing_base_and_changed_padding_are_fatal(self):
        pack = self.path / 'base.pack'
        saved = self.path / 'saved.pack'
        pack.rename(saved)
        with self.assertRaises(ChunkContainerError):
            ChunkedContainerReader(self.path)
        pack.symlink_to(saved.name)
        with self.assertRaises(ChunkContainerError):
            ChunkedContainerReader(self.path)
        pack.unlink()
        saved.rename(pack)
        with ChunkedContainerReader(self.path) as reader:
            data = bytearray(pack.read_bytes())
            data[-1] ^= 1
            pack.write_bytes(data)
            with self.assertRaises(ChunkContainerError):
                reader.read_chunk('z', 0, 0)

    def test_invalid_index_graph_extents_and_versions_reject(self):
        index = (self.path / 'index.bin').read_bytes()
        manifest = (self.path / 'manifest.json').read_bytes()
        mutations = [
            lambda r: r[0].update(offset=1),
            lambda r: r[1].update(offset=0),
            lambda r: r[0].update(offset=2**63 - 4096),
            lambda r: r[0].update(optional=True),
            lambda r: r[0].update(length=True),
            lambda r: r[0].update(dependencies=''),
            lambda r: r[0].update(id=r[1]['id']),
            lambda r: r[0].update(pack='../base.pack'),
            lambda r: r[0]['metadata'].update(tile_column=1),
            lambda r: r[0]['metadata'].update(code_bytes=4096.0),
            lambda r: next(e for e in r if e['stage'] == 1).update(dependencies=[]),
            lambda r: r.pop(0),
        ]
        for mutation in mutations:
            (self.path / 'index.bin').write_bytes(index)
            (self.path / 'manifest.json').write_bytes(manifest)
            self.rewrite_records(mutation)
            with self.assertRaises(ChunkContainerError):
                ChunkedContainerReader(self.path)

    def test_sha_json_and_metadata_size_failures(self):
        original = (self.path / 'manifest.json').read_bytes()
        for invalid in (b'\xff', original + b'x', b'{"format":1,"format":2}',
                        b' ' * (16 * 1024 * 1024 + 1),
                        original.replace(b'"format_version":2', b'"format_version":1e999')):
            (self.path / 'manifest.json').write_bytes(invalid)
            with self.assertRaises(ChunkContainerError):
                ChunkedContainerReader(self.path)
        (self.path / 'manifest.json').write_bytes(original)
        pack = self.path / 'refine-1.pack'
        raw = pack.read_bytes()
        pack.write_bytes(b'x' + raw[1:])
        with self.assertRaises(ChunkContainerError):
            ChunkedContainerReader(self.path)
        pack.write_bytes(raw)
        index = self.path / 'index.bin'
        index.write_bytes(b'x' + index.read_bytes()[1:])
        with self.assertRaises(ChunkContainerError):
            ChunkedContainerReader(self.path)

    def test_fifo_is_rejected_without_blocking(self):
        (self.path / 'base.pack').unlink()
        os.mkfifo(self.path / 'base.pack')
        with self.assertRaises(ChunkContainerError):
            ChunkedContainerReader(self.path)

    def test_packet_resource_ceiling_and_closed_reader(self):
        with self.assertRaises(ChunkContainerError):
            ChunkedContainerReader(self.path, max_packet_bytes=8191)
        reader = ChunkedContainerReader(self.path)
        reader.close()
        reader.close()
        with self.assertRaises(ChunkContainerError):
            reader.read_chunk('z', 0, 0)

    def test_unpaired_unicode_is_rejected(self):
        original = (self.path / 'manifest.json').read_bytes()
        for invalid in ({'bad': '\ud800'}, {'\ud800': 'bad'}):
            (self.path / 'manifest.json').write_bytes(original)
            self.rewrite_manifest(lambda m: m.update(metadata=invalid))
            with self.assertRaises(ChunkContainerError):
                with ChunkedContainerReader(self.path):
                    pass

    def test_binary_envelope_is_checked_after_valid_sha(self):
        original = (self.path / 'index.bin').read_bytes()
        for invalid in (original[:8] + struct.pack('<H', 1) + original[10:],
                        original[:10] + struct.pack('<H', 1) + original[12:],
                        original[:-1], original + b'\0',
                        original[:16] + struct.pack('<I', 2**32 - 1) + original[20:]):
            (self.path / 'index.bin').write_bytes(invalid)
            self.rewrite_manifest(lambda m: m['index'].update(
                size=len(invalid), sha256=hashlib.sha256(invalid).hexdigest()))
            with self.assertRaises(ChunkContainerError):
                with ChunkedContainerReader(self.path):
                    pass

    def test_missing_optional_pack_does_not_bypass_extent_checks(self):
        (self.path / 'refine-1.pack').unlink()
        self.rewrite_manifest(lambda m: next(p for p in m['packs']
            if p['name'] == 'refine-1.pack').update(size=0))
        with self.assertRaises(ChunkContainerError):
            with ChunkedContainerReader(self.path):
                pass

    def test_numeric_chunk_order_and_exact_disk_payloads(self):
        from harpq.chunk_codec import extract_chunk, reassemble_chunks

        other = self.path.parent / 'wide'
        matrix = patterned_matrix((129, 1665), group_size=1, stage_count=2)
        write_chunked_container(other, {'wide': matrix}, max_packet_bytes=40960)
        with ChunkedContainerReader(other) as reader:
            layout = reader.layout('wide')
            self.assertGreater(layout.chunk_count, 10)
            for stage in range(2):
                records = [r for r in reader.records if r.stage == stage]
                self.assertEqual([r.metadata['chunk_index'] for r in records],
                                 list(range(layout.chunk_count)))
                self.assertEqual([r.offset for r in records], sorted(r.offset for r in records))
            payloads = {(stage, chunk.index): reader.read_chunk('wide', stage, chunk.index)
                        for stage in range(2) for chunk in layout.chunks()}
            for (stage, index), payload in payloads.items():
                self.assertEqual(payload, extract_chunk(matrix, layout, index, stage))
            restored = reassemble_chunks(layout, payloads, prefix=2)
            for actual, expected in zip(restored.stages, matrix.stages):
                self.assertEqual(actual.packed_codes.tobytes(), expected.packed_codes.tobytes())
                self.assertEqual(actual.scales.tobytes(), expected.scales.tobytes())


if __name__ == '__main__':
    unittest.main()
