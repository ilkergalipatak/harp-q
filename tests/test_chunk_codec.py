from __future__ import annotations

import dataclasses
import unittest

import numpy as np

from harpq.chunk_codec import (
    ChunkCodecError, ChunkLayout, decode_chunk, extract_chunk, plan_chunks, reassemble_chunks,
)
from harpq.quantization import ProgressiveQuantizedMatrix, ProgressiveStage, pack_2bit


def patterned_matrix(shape=(129, 1665), group_size=32, stage_count=4):
    padded = tuple((n + 127) // 128 * 128 for n in shape)
    r, c = np.indices(padded)
    scales_shape = (padded[0] // 128, padded[1] // 128, 128, 128 // group_size)
    stages = []
    for stage in range(stage_count):
        codes = ((r * 3 + c // 5 + stage) % 4 - 2).astype(np.int8)
        scales = ((np.arange(np.prod(scales_shape)) + stage) % 19 / 32).astype(
            np.float16
        ).reshape(scales_shape)
        stages.append(ProgressiveStage(pack_2bit(codes), scales))
    return ProgressiveQuantizedMatrix(shape, padded, (128, 128), group_size, tuple(stages))


class ChunkLayoutTests(unittest.TestCase):
    def test_budget_examples_and_row_tail_order(self):
        for cap, tiles, logical, physical in [
            (8192, 1, 5140, 8192), (65536, 12, 61460, 65536),
            (262144, 51, 261140, 262144), (1048576, 204, 1044500, 1048576),
        ]:
            layout = plan_chunks((129, 32769), group_size=32, max_packet_bytes=cap)
            self.assertEqual(layout.chunk_tile_columns, tiles)
            self.assertEqual(layout.chunk(0).logical_bytes, logical)
            self.assertEqual(layout.chunk(0).physical_bytes, physical)
            self.assertTrue(all(c.physical_bytes <= cap for c in layout.chunks()))
        layout = plan_chunks((129, 1665), group_size=32, max_packet_bytes=65536)
        self.assertEqual([(c.tile_row, c.tile_column, c.tile_count) for c in layout.chunks()],
                         [(0, 0, 12), (0, 12, 2), (1, 0, 12), (1, 12, 2)])
        self.assertEqual((layout.chunk(3).valid_rows, layout.chunk(3).valid_columns), (1, 129))
        self.assertEqual(layout, plan_chunks((129, 1665), group_size=32, max_packet_bytes=65536))

    def test_invalid_boundaries_fail_without_allocating_weights(self):
        for shape in [(0, 1), (-1, 1), (True, 1), (1.5, 1), (1,), (2**63, 1), (2**40, 2**40)]:
            with self.subTest(shape=shape), self.assertRaises(ChunkCodecError):
                plan_chunks(shape)
        for kwargs in [dict(group_size=g) for g in (0, 3, 256, True, 32.0)] + [
            dict(max_packet_bytes=b) for b in (0, -4096, 4096, 8193, True, 2**63)
        ] + [dict(stage_count=s) for s in (0, 5, True, 2.0)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ChunkCodecError):
                plan_chunks((129, 129), **kwargs)
        layout = plan_chunks((129, 129))
        for index in (-1, layout.chunk_count, True, 1.0):
            with self.assertRaises(ChunkCodecError):
                layout.chunk(index)
        with self.assertRaises(ChunkCodecError):
            dataclasses.replace(layout, chunk_tile_columns=3)
        with self.assertRaises(ChunkCodecError):
            ChunkLayout((128, 2**40), 32, 4, 2**30)


class ChunkCodecTests(unittest.TestCase):
    def test_reassembly_is_bit_exact_at_every_prefix_and_edge(self):
        for shape in [(1, 1), (3, 129), (129, 7), (129, 1665), (257, 4097)]:
            matrix = patterned_matrix(shape)
            layout = plan_chunks(shape, group_size=32, max_packet_bytes=65536)
            payloads = {}
            for stage in range(4):
                for chunk in layout.chunks():
                    payload = extract_chunk(matrix, layout, chunk.index, stage)
                    self.assertEqual(payload, extract_chunk(matrix, layout, chunk.index, stage))
                    self.assertEqual(len(payload), chunk.logical_bytes)
                    payloads[stage, chunk.index] = payload
                restored = reassemble_chunks(layout, payloads, prefix=stage + 1)
                for original, actual in zip(matrix.stages, restored.stages):
                    self.assertEqual(original.packed_codes.tobytes(), actual.packed_codes.tobytes())
                    self.assertEqual(original.scales.tobytes(), actual.scales.tobytes())
                np.testing.assert_array_equal(matrix.dequantize(stage + 1), restored.dequantize())

    def test_local_code_order_and_scale_bits_not_just_inverse_roundtrip(self):
        matrix = patterned_matrix()
        layout = plan_chunks(matrix.original_shape, group_size=32, max_packet_bytes=65536)
        chunk = layout.chunk(3)
        decoded = decode_chunk(layout, 3, 2, extract_chunk(matrix, layout, 3, 2))
        r, c = np.indices((128, 256))
        expected = (( (r + 128) * 3 + (c + 1536) // 5 + 2) % 4 - 2).astype(np.int8)
        np.testing.assert_array_equal(decoded.packed_codes, pack_2bit(expected))
        np.testing.assert_array_equal(decoded.scales.view(np.uint16),
                                      matrix.stages[2].scales[1:2, 12:14].view(np.uint16))
        self.assertEqual(chunk.scale_shape, (1, 2, 128, 4))

    def test_group_sizes_and_short_stage_counts(self):
        for group in (1, 2, 4, 8, 16, 32, 64, 128):
            matrix = patterned_matrix((1, 129), group, 1)
            layout = plan_chunks(matrix.original_shape, group_size=group, stage_count=1)
            payloads = {(0, c.index): extract_chunk(matrix, layout, c.index, 0) for c in layout.chunks()}
            restored = reassemble_chunks(layout, payloads, prefix=1)
            self.assertEqual(restored.stages[0].scales.tobytes(), matrix.stages[0].scales.tobytes())

    def test_bad_payload_geometry_stage_and_coverage_reject(self):
        matrix = patterned_matrix((1, 129))
        layout = plan_chunks(matrix.original_shape, group_size=32, max_packet_bytes=8192)
        payload = extract_chunk(matrix, layout, 0, 0)
        for invalid in (payload[:-1], payload + b'x', b'x' + payload[1:]):
            with self.assertRaises(ChunkCodecError):
                decode_chunk(layout, 0, 0, invalid)
        for stage in (-1, True, 4, 1):
            with self.assertRaises(ChunkCodecError):
                decode_chunk(layout, 0, stage, payload)
        with self.assertRaises(ChunkCodecError):
            extract_chunk(matrix, plan_chunks((2, 129), group_size=32), 0, 0)
        for payloads in ({}, {(0, 0): payload}, {(0, 0): payload, (0, 2): payload},
                         {(False, 0): payload, (0, 1): payload}):
            with self.assertRaises(ChunkCodecError):
                reassemble_chunks(layout, payloads, prefix=1)


if __name__ == '__main__':
    unittest.main()
