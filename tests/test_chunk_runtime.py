from __future__ import annotations

import unittest
import numpy as np

from harpq.chunk_codec import extract_chunk, plan_chunks
from harpq.chunk_runtime import ChunkReadError, ChunkStop, run_chunked_reference
from harpq.quantization import progressive_matmul, quantize_progressive
from test_chunk_codec import patterned_matrix


class ChunkRuntimeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2901)
        self.matrix = quantize_progressive(rng.standard_normal((129, 257), dtype=np.float32) / 4,
                                           group_size=32)
        self.layout = plan_chunks(self.matrix.original_shape, group_size=32, max_packet_bytes=8192)
        self.payloads = {(s, c.index): extract_chunk(self.matrix, self.layout, c.index, s)
                         for s in range(4) for c in self.layout.chunks()}
        self.x = rng.standard_normal(257, dtype=np.float32) / 4
        self.bias = rng.standard_normal(129, dtype=np.float32) / 4

    def run_reference(self, prefix=4, **kwargs):
        return run_chunked_reference(self.layout, self.x, prefix,
                                     read_chunk=kwargs.pop('read_chunk', lambda s, c: self.payloads[s, c]),
                                     bias=kwargs.pop('bias', self.bias), **kwargs)

    def test_all_prefixes_bias_and_deterministic_byte_accounting(self):
        for bias in (None, self.bias):
            for prefix in range(1, 5):
                result = self.run_reference(prefix, bias=bias)
                expected = progressive_matmul(self.x, self.matrix, prefix=prefix, bias=bias)
                np.testing.assert_allclose(result.output, expected, atol=2e-4, rtol=2e-4)
                np.testing.assert_array_equal(result.output, self.run_reference(prefix, bias=bias).output)
                self.assertEqual(result.effective_prefix, prefix)
                self.assertEqual(result.stop, ChunkStop.TARGET)
                self.assertEqual(result.read_attempts, prefix * self.layout.chunk_count)
                expected_bytes = sum(len(v) for (s, _), v in self.payloads.items() if s < prefix)
                self.assertEqual(result.logical_bytes_read, expected_bytes)
                self.assertEqual(result.committed_logical_bytes, expected_bytes)
                self.assertEqual(result.discarded_chunks, 0)

    def test_missing_optional_preflight_does_not_read_partial_stage(self):
        for stage in range(1, 4):
            reads = []
            def read(s, c):
                reads.append((s, c))
                return self.payloads[s, c]
            result = self.run_reference(read_chunk=read, available=lambda s, c: (s, c) != (stage, 2))
            np.testing.assert_array_equal(result.output, self.run_reference(stage).output)
            self.assertEqual(result.stop, ChunkStop.UNAVAILABLE)
            self.assertEqual(result.effective_prefix, stage)
            self.assertTrue(all(s < stage for s, _ in reads))

    def test_late_optional_payload_failure_discards_entire_candidate(self):
        for stage in range(1, 4):
            for failed in (0, 2, self.layout.chunk_count - 1):
                reads = []
                def read(s, c):
                    reads.append((s, c))
                    payload = self.payloads[s, c]
                    return b'x' + payload[1:] if (s, c) == (stage, failed) else payload
                result = self.run_reference(read_chunk=read)
                np.testing.assert_array_equal(result.output, self.run_reference(stage).output)
                self.assertEqual(result.effective_prefix, stage)
                self.assertEqual(result.stop, ChunkStop.INVALID)
                self.assertEqual(result.discarded_chunks, failed)
                self.assertEqual(result.read_attempts, stage * self.layout.chunk_count + failed + 1)
                self.assertEqual(result.logical_bytes_read, sum(len(self.payloads[k]) for k in reads))
                self.assertEqual(result.committed_logical_bytes,
                                 sum(len(v) for (s, _), v in self.payloads.items() if s < stage))
                self.assertEqual(reads[-1], (stage, failed))

    def test_required_failure_is_fatal_and_unexpected_errors_are_not_fallback(self):
        with self.assertRaises(ChunkReadError):
            self.run_reference(available=lambda s, c: (s, c) != (0, 2))
        def read(s, c):
            if c == 2:
                raise ChunkReadError('injected I/O failure')
            return self.payloads[s, c]
        with self.assertRaises(ChunkReadError):
            self.run_reference(read_chunk=read)
        def unexpected(s, c):
            if s == 1:
                raise RuntimeError('unexpected failure')
            return self.payloads[s, c]
        with self.assertRaisesRegex(RuntimeError, 'unexpected'):
            self.run_reference(read_chunk=unexpected)

    def test_optional_read_error_preserves_committed_prefix(self):
        def read(s, c):
            if (s, c) == (2, 3):
                raise ChunkReadError('injected failed read')
            return self.payloads[s, c]
        result = self.run_reference(read_chunk=read)
        np.testing.assert_array_equal(result.output, self.run_reference(2).output)
        self.assertEqual(result.discarded_chunks, 3)
        self.assertEqual(result.read_attempts, 2 * self.layout.chunk_count + 4)

    def test_input_validation_precedes_reads(self):
        def read(s, c):
            self.fail('read performed before input validation')
        for prefix in (0, 5, True, 1.5):
            with self.assertRaises(ValueError):
                self.run_reference(prefix, read_chunk=read)
        for x in ([], np.ones(258), np.full(257, np.nan), np.full(257, np.inf),
                  np.ones(257, dtype=complex)):
            with self.assertRaises(ValueError):
                run_chunked_reference(self.layout, x, 1, read_chunk=read)
        for bias in (np.ones(128), np.full(129, np.inf), np.ones(129, dtype=complex)):
            with self.assertRaises(ValueError):
                self.run_reference(read_chunk=read, bias=bias)

    def test_wide_multichunk_edges_and_cancelling_inputs(self):
        for shape in ((1, 1), (129, 7), (257, 4097), (129, 32769)):
            matrix = patterned_matrix(shape)
            layout = plan_chunks(shape, group_size=32, max_packet_bytes=65536)
            x = np.linspace(-1 / 128, 1 / 128, shape[1], dtype=np.float32)
            x[1::2] *= -1
            for prefix in range(1, 5):
                result = run_chunked_reference(layout, x, prefix,
                    read_chunk=lambda s, c: extract_chunk(matrix, layout, c, s))
                expected = progressive_matmul(x, matrix, prefix=prefix)
                np.testing.assert_allclose(result.output, expected, atol=2e-4, rtol=2e-4)


if __name__ == '__main__':
    unittest.main()
