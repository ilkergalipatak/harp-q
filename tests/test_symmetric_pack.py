"""Unit tests for HQSP0001 4096-byte-aligned symmetric progressive pack format."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from harpq.integrity import ChecksumMismatchError, IntegrityError, crc32c
from harpq.symmetric_pack import (
    ALIGNMENT,
    SymmetricPackReader,
    SymmetricPackWriter,
    _fast_crc32c,
    write_symmetric_pack,
)
from harpq.symmetric_progressive import quantize_symmetric_progressive


class SymmetricPackTests(unittest.TestCase):
    def test_fast_crc32c_matches_canonical_reference(self) -> None:
        rng = np.random.default_rng(1)
        for size in (0, 1, 7, 64, 4096, 8195, 16384):
            blob = rng.integers(0, 256, size=size, dtype=np.uint8).tobytes()
            self.assertEqual(_fast_crc32c(blob), crc32c(blob))

    def test_exact_round_trip_4096_alignment_and_zero_scale_overhead_on_nested(self) -> None:
        rng = np.random.default_rng(2026)
        w1 = rng.normal(0.0, 0.05, size=(256, 256)).astype(np.float32)
        w2 = rng.normal(0.0, 0.08, size=(130, 150)).astype(np.float32)  # edge-padded!
        q1 = quantize_symmetric_progressive(w1, mode="nested", rotated=True, seed=101)
        q2 = quantize_symmetric_progressive(w2, mode="clipped_nested", rotated=True, seed=202)

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp) / "pack"
            manifest = write_symmetric_pack(
                pack_dir,
                {"m_nested": q1, "m_clipped": q2},
                metadata={"model": "unit-test"},
            )
            self.assertEqual(manifest["alignment"], ALIGNMENT)
            self.assertEqual(manifest["metadata"]["model"], "unit-test")

            # Every pack file size must be a multiple of 4096 bytes.
            for fname in manifest["stage_files"]:
                self.assertEqual((pack_dir / fname).stat().st_size % ALIGNMENT, 0)

            reader = SymmetricPackReader(pack_dir, use_odirect=False)
            # Nested stages 1..3 must carry ZERO scale bytes on disk!
            for s in (1, 2, 3):
                self.assertEqual(reader.records[("m_nested", s)].scale_bytes, 0)
            self.assertGreater(reader.records[("m_nested", 0)].scale_bytes, 0)

            for name, orig in (("m_nested", q1), ("m_clipped", q2)):
                for prefix in (1, 2, 3, 4):
                    loaded, rep = reader.load_matrix(name, requested_prefix=prefix, strict=True)
                    self.assertEqual(rep.achieved_prefix, prefix)
                    self.assertEqual(rep.read_calls, prefix)
                    self.assertEqual(rep.rejected_stages, ())
                    np.testing.assert_array_equal(loaded.dequantize(prefix), orig.dequantize(prefix))

    def test_missing_optional_residual_falls_back_gracefully_without_crash(self) -> None:
        rng = np.random.default_rng(77)
        w = rng.normal(0.0, 0.05, size=(128, 256)).astype(np.float32)
        q = quantize_symmetric_progressive(w, mode="nested", rotated=True)

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp) / "pack"
            write_symmetric_pack(pack_dir, {"layer0": q})

            # Remove refine-2.pack -> requesting p4 must cleanly fall back to p2 (base + refine-1)
            (pack_dir / "refine-2.pack").unlink()
            reader = SymmetricPackReader(pack_dir)
            loaded, rep = reader.load_matrix("layer0", requested_prefix=4, strict=False)
            self.assertEqual(rep.achieved_prefix, 2)
            self.assertEqual(len(rep.rejected_stages), 1)
            np.testing.assert_array_equal(loaded.dequantize(2), q.dequantize(2))

            # Remove refine-1.pack -> must cleanly execute standalone base p1
            (pack_dir / "refine-1.pack").unlink()
            loaded_base, rep_base = reader.load_matrix("layer0", requested_prefix=4, strict=False)
            self.assertEqual(rep_base.achieved_prefix, 1)
            np.testing.assert_array_equal(loaded_base.dequantize(1), q.dequantize(1))

            # Removing mandatory base.pack must fail explicitly!
            (pack_dir / "base.pack").unlink()
            with self.assertRaises(FileNotFoundError):
                reader.load_matrix("layer0", requested_prefix=1, strict=False)

    def test_tamper_detection_rejects_corrupted_optional_or_base_packet(self) -> None:
        rng = np.random.default_rng(88)
        w = rng.normal(0.0, 0.05, size=(128, 256)).astype(np.float32)
        q = quantize_symmetric_progressive(w, mode="nested", rotated=True)

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp) / "pack"
            write_symmetric_pack(pack_dir, {"layer0": q})

            # Flip 1 bit inside refine-1.pack payload
            p1_path = pack_dir / "refine-1.pack"
            data = bytearray(p1_path.read_bytes())
            data[100] ^= 0x01
            p1_path.write_bytes(bytes(data))

            reader = SymmetricPackReader(pack_dir)
            # Strict mode raises ChecksumMismatchError
            with self.assertRaises(ChecksumMismatchError):
                reader.load_matrix("layer0", requested_prefix=2, strict=True)
            # Resilient mode rejects stage 1 and falls back cleanly to verified base p1!
            loaded, rep = reader.load_matrix("layer0", requested_prefix=4, strict=False)
            self.assertEqual(rep.achieved_prefix, 1)
            self.assertEqual(rep.rejected_stages[0][0], 1)
            np.testing.assert_array_equal(loaded.dequantize(1), q.dequantize(1))

            # Corrupting mandatory base.pack must ALWAYS raise even when strict=False!
            base_path = pack_dir / "base.pack"
            bdata = bytearray(base_path.read_bytes())
            bdata[100] ^= 0x01
            base_path.write_bytes(bytes(bdata))
            with self.assertRaises(ChecksumMismatchError):
                reader.load_matrix("layer0", requested_prefix=1, strict=False)

            # Corrupting index.bin must fail on reader open
            idx_path = pack_dir / "index.bin"
            idata = bytearray(idx_path.read_bytes())
            idata[-1] ^= 0x01
            idx_path.write_bytes(bytes(idata))
            with self.assertRaises(ChecksumMismatchError):
                SymmetricPackReader(pack_dir)

    def test_streaming_writer_and_incremental_load_stage_zero_repack(self) -> None:
        rng = np.random.default_rng(5151)
        w0 = rng.normal(0.0, 0.04, size=(128, 256)).astype(np.float32)
        w1 = rng.normal(0.0, 0.06, size=(256, 128)).astype(np.float32)
        q0 = quantize_symmetric_progressive(w0, mode="nested", rotated=True, seed=11, stage_count=3)
        q1 = quantize_symmetric_progressive(w1, mode="nested", rotated=True, seed=22, stage_count=3)

        with tempfile.TemporaryDirectory() as tmp:
            dir_batch = Path(tmp) / "batch"
            dir_stream = Path(tmp) / "stream"
            m_batch = write_symmetric_pack(dir_batch, {"a": q0, "b": q1}, metadata={"src": "g51"})
            with SymmetricPackWriter(dir_stream, max_stages=3, metadata={"src": "g51"}) as writer:
                writer.add_matrix("a", q0)
                writer.add_matrix("b", q1)
                m_stream = writer.finalize()

            self.assertEqual(m_batch, m_stream)
            for fname in ("base.pack", "refine-1.pack", "refine-2.pack", "index.bin", "manifest.json"):
                self.assertEqual((dir_batch / fname).read_bytes(), (dir_stream / fname).read_bytes())

            # Incremental stage-by-stage load (zero re-read of earlier stages)
            reader = SymmetricPackReader(dir_stream, use_odirect=False)
            r0 = reader.load_stage("a", 0)
            r1 = reader.load_stage("a", 1, expected_parent_sha256=r0.sha256)
            r2 = reader.load_stage("a", 2, expected_parent_sha256=r1.sha256)
            self.assertEqual(r0.stage.packed_codes, q0.stages[0].packed_codes)
            self.assertEqual(r1.stage.packed_codes, q0.stages[1].packed_codes)
            self.assertEqual(r2.stage.packed_codes, q0.stages[2].packed_codes)
            np.testing.assert_array_equal(r0.stage.scales, q0.stages[0].scales)
            self.assertIsNone(r1.stage.scales)
            self.assertIsNone(r2.stage.scales)

            # Wrong parent SHA-256 must fail explicitly!
            with self.assertRaises(IntegrityError):
                reader.load_stage("a", 2, expected_parent_sha256="0" * 64)

    def test_hqsp0002_group_sizes_32_and_64_matched_rht_roundtrip_and_fallback(self) -> None:
        rng = np.random.default_rng(6502)
        w = rng.normal(0.0, 0.05, size=(130, 256)).astype(np.float32)
        x = rng.normal(0.0, 0.5, size=(3, 256)).astype(np.float32)
        for gs in (32, 64):
            q = quantize_symmetric_progressive(w, mode="nested", rotated=True, seed=2026, stage_count=3, group_size=gs)
            self.assertEqual(q.group_size, gs)
            self.assertEqual(q.stages[0].scales.shape, (2, 2, 128, 128 // gs))
            with tempfile.TemporaryDirectory() as tmp:
                pdir = Path(tmp) / f"hqsp0002_g{gs}"
                manifest = write_symmetric_pack(pdir, {"w": q}, metadata={"codec": f"hqsp0002_g{gs}"})
                self.assertEqual(manifest["format"], "HQSP0002")
                self.assertEqual(manifest["version"], 2)
                reader = SymmetricPackReader(pdir, use_odirect=False)
                loaded, report = reader.load_matrix("w", requested_prefix=3, strict=True)
                self.assertEqual(loaded.group_size, gs)
                self.assertEqual(report.achieved_prefix, 3)
                for pref in (1, 2, 3):
                    np.testing.assert_allclose(loaded.dequantize(pref), q.dequantize(pref), atol=1e-6)
                    np.testing.assert_allclose(loaded.matmul(x, pref), q.matmul(x, pref), atol=1e-5)
                # Resilient fallback on corrupted optional stage 2 still works in HQSP0002!
                ref2 = pdir / "refine-2.pack"
                raw = bytearray(ref2.read_bytes())
                raw[72] ^= 0x80
                ref2.write_bytes(bytes(raw))
                fb_mat, fb_rep = reader.load_matrix("w", requested_prefix=3, strict=False)
                self.assertEqual(fb_rep.achieved_prefix, 2)
                self.assertEqual(len(fb_rep.rejected_stages), 1)
                np.testing.assert_allclose(fb_mat.dequantize(2), q.dequantize(2), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
