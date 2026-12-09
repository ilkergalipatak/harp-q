"""Deterministic unit tests for G73 / S8 HQGOE001 (OpenAI gpt-oss 20B / 120B) support."""

from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from harpq.gguf_tokenizer import TOKENIZER_FILENAME, GgufTokenizer, inspect_gguf_header
from harpq.integrity import crc32c
from harpq.model_runtime import (
    HostResources,
    inspect_model_pack,
    plan_execution,
    verify_model_pack,
)

SECTOR = 4096


def _align_up(x: int, a: int = SECTOR) -> int:
    return (x + a - 1) & ~(a - 1)


def _dequant_mxfp4_ref(raw_u8: np.ndarray) -> np.ndarray:
    """Bit-exact reference matching llama.cpp dequantize_row_mxfp4 + ggml_e8m0_to_fp32_half."""
    kvalues = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)
    raw = np.asarray(raw_u8, dtype=np.uint8).reshape(-1, 17)
    e = raw[:, 0].astype(np.uint32)
    bits = np.where(e < 2, np.uint32(0x00200000) << e, (e - np.uint32(1)) << np.uint32(23))
    d = bits.view(np.float32)[:, None]
    qs = raw[:, 1:17]
    return (np.concatenate([kvalues[qs & 0x0F], kvalues[qs >> 4]], axis=1) * d).reshape(-1)


def _write_synthetic_gptoss_gguf(path: Path) -> None:
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, pack_str("gptoss")),
        ("general.name", 8, pack_str("gpt-oss-120b-synth")),
        ("gptoss.block_count", 4, struct.pack("<I", 36)),
        ("gptoss.embedding_length", 4, struct.pack("<I", 2880)),
        ("gptoss.feed_forward_length", 4, struct.pack("<I", 2880)),
        ("gptoss.attention.head_count", 4, struct.pack("<I", 64)),
        ("gptoss.attention.head_count_kv", 4, struct.pack("<I", 8)),
        ("gptoss.expert_count", 4, struct.pack("<I", 128)),
        ("gptoss.expert_used_count", 4, struct.pack("<I", 4)),
        ("tokenizer.ggml.model", 8, pack_str("gpt2")),
    ]
    toks = ["!", "a", "<|endoftext|>", "<|return|>", "<|start|>", "<|end|>", "<|message|>", "<|channel|>"]
    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 0, len(kvs) + 1))
        for k, vt, payload in kvs:
            f.write(pack_str(k))
            f.write(struct.pack("<I", vt))
            f.write(payload)
        f.write(pack_str("tokenizer.ggml.tokens"))
        f.write(struct.pack("<IIQ", 9, 8, len(toks)))
        for t in toks:
            f.write(pack_str(t))


def _write_synthetic_hqgoe001_pack(pack_dir: Path, *, n_layers: int = 2, n_experts: int = 4) -> None:
    pack_dir.mkdir(parents=True, exist_ok=True)
    hidden = 128
    hidden_pad = 128
    q_dim = 128
    kv_dim = 64
    head_dim = 64
    n_heads = 2
    n_kv_heads = 1
    top_k = 2
    exp_inter = 128
    vocab = 128

    s0_pay = b"\x11" * 256
    s1_pay = b"\x22" * 192
    exp_s0_pkt = _align_up(64 + len(s0_pay))
    exp_s1_pkt = _align_up(64 + len(s1_pay))

    sec0 = b"\x00\x01\x02\x03" * 64
    sec1 = b"\x04\x05\x06\x07" * 64
    secs = [
        ("attn_norms", SECTOR, len(sec0), crc32c(sec0)),
        ("ffn_norms", 2 * SECTOR, len(sec1), crc32c(sec1)),
    ]
    hdr = bytearray(SECTOR)
    struct.pack_into(
        "<8sIIIIIIIIIIIIIIIfffffIII",
        hdr,
        0,
        b"HQGOE001",
        1,
        n_layers,
        hidden,
        hidden_pad,
        q_dim,
        kv_dim,
        head_dim,
        n_heads,
        n_kv_heads,
        n_experts,
        top_k,
        exp_inter,
        vocab,
        128,
        4096,
        1e-5,
        150000.0,
        32.0,
        1.702,
        7.0,
        exp_s0_pkt,
        exp_s1_pkt,
        len(secs),
    )
    for idx, (_n, soff, slen, scrc) in enumerate(secs):
        struct.pack_into("<QQII", hdr, 128 + idx * 24, soff, slen, scrc, 0)

    with (pack_dir / "trunk_gptoss.bin").open("wb") as ft:
        ft.write(hdr)
        for blob in (sec0, sec1):
            ft.write(blob)
            ft.write(b"\x00" * (_align_up(len(blob)) - len(blob)))

    (pack_dir / "token_embd_f16.bin").write_bytes(b"\x00" * (vocab * SECTOR))
    (pack_dir / "rht_signs_4096.bin").write_bytes(b"\x01" * 4096)

    with (pack_dir / "experts_s0.bin").open("wb") as f0, (pack_dir / "experts_s1.bin").open("wb") as f1:
        for l in range(n_layers):
            for e in range(n_experts):
                gid = l * n_experts + e
                b0 = bytearray(exp_s0_pkt)
                struct.pack_into("<4sIIIIII", b0, 0, b"HQE0", gid, l, e, 0, len(s0_pay), crc32c(s0_pay))
                b0[64 : 64 + len(s0_pay)] = s0_pay
                f0.write(b0)

                b1 = bytearray(exp_s1_pkt)
                struct.pack_into("<4sIIIIII", b1, 0, b"HQE1", gid, l, e, 1, len(s1_pay), crc32c(s1_pay))
                b1[64 : 64 + len(s1_pay)] = s1_pay
                f1.write(b1)

    tok = GgufTokenizer(
        model_type="gpt2",
        tokens=["!", "Ġhi", "<|endoftext|>", "<|return|>", "<|call|>", "<|start|>", "<|end|>", "<|message|>", "<|channel|>"],
        token_types=[1, 1, 3, 3, 3, 3, 3, 3, 3],
        eos_token_id=2,
        add_bos_token=False,
        architecture="gptoss",
        model_name="gpt-oss-synth",
    )
    tok.save(pack_dir / TOKENIZER_FILENAME)

    manifest = {
        "format": "HQGOE001",
        "model_name": "gpt-oss-120b-synth",
        "n_layers": n_layers,
        "hidden": hidden,
        "hidden_pad": hidden_pad,
        "q_dim": q_dim,
        "kv_dim": kv_dim,
        "head_dim": head_dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "n_experts": n_experts,
        "top_k": top_k,
        "exp_inter": exp_inter,
        "vocab": vocab,
        "sliding_window": 128,
        "group_size": 32,
        "exp_s0_pkt_bytes": exp_s0_pkt,
        "exp_s1_pkt_bytes": exp_s1_pkt,
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


class GptOssSmallPcTests(unittest.TestCase):
    def test_mxfp4_dequant_exact_nibbles_and_e8m0_scales(self) -> None:
        b0 = np.zeros(17, dtype=np.uint8)
        b0[0] = 128  # scale = 1.0
        lo_codes = np.arange(16, dtype=np.uint8)
        hi_codes = (15 - lo_codes).astype(np.uint8)
        b0[1:] = lo_codes | (hi_codes << 4)

        b1 = np.zeros(17, dtype=np.uint8)
        b1[0] = 127  # scale = 0.5
        b1[1:] = 7 | (15 << 4)

        b2 = np.zeros(17, dtype=np.uint8)
        b2[0] = 0
        b2[1] = 2 | (10 << 4)
        b3 = np.zeros(17, dtype=np.uint8)
        b3[0] = 1
        b3[1] = 2 | (10 << 4)

        got = _dequant_mxfp4_ref(np.stack([b0, b1, b2, b3], axis=0))
        expected_lut = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)
        np.testing.assert_array_equal(got[0:16], expected_lut)
        np.testing.assert_array_equal(got[16:32], expected_lut[::-1])
        np.testing.assert_allclose(got[32:48], 6.0, rtol=0, atol=0)
        np.testing.assert_allclose(got[48:64], -6.0, rtol=0, atol=0)
        self.assertEqual(got[64], np.float32(2.0 * (2.0 ** -128)))
        self.assertEqual(got[64 + 16], np.float32(-2.0 * (2.0 ** -128)))
        self.assertEqual(got[96], np.float32(2.0 * (2.0 ** -127)))
        self.assertEqual(got[96 + 16], np.float32(-2.0 * (2.0 ** -127)))

    def test_gptoss_math_primitives_sinks_and_clamped_swiglu(self) -> None:
        logits = np.array([2.0, 0.0], dtype=np.float64)
        sink = 2.0
        comb = np.append(logits, sink)
        probs = np.exp(comb - comb.max())
        probs /= probs.sum()
        kept = probs[:-1]
        self.assertLess(float(kept.sum()), 0.65)
        mx = max(logits[0], logits[1], sink)
        sum_w = math.exp(sink - mx) + math.exp(logits[0] - mx) + math.exp(logits[1] - mx)
        w_split = np.array([math.exp(logits[0] - mx) / sum_w, math.exp(logits[1] - mx) / sum_w])
        np.testing.assert_allclose(w_split, kept, rtol=1e-12, atol=1e-12)

        alpha, limit = 1.702, 7.0
        g_raw = np.array([-20.0, 0.0, 10.0], dtype=np.float64)
        u_raw = np.array([-20.0, 0.0, 10.0], dtype=np.float64)
        g = np.minimum(g_raw, limit)
        u = np.clip(u_raw, -limit, limit)
        act = (u + 1.0) * (g / (1.0 + np.exp(-alpha * g)))
        self.assertLess(abs(float(act[0])), 1e-10)
        self.assertEqual(float(act[1]), 0.0)
        self.assertTrue(math.isclose(float(act[2]), 8.0 * (7.0 / (1.0 + math.exp(-1.702 * 7.0))), rel_tol=1e-12))

    def test_gptoss_gguf_header_and_harmony_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf_path = Path(td) / "gpt-oss-120b.gguf"
            _write_synthetic_gptoss_gguf(gguf_path)

            hdr = inspect_gguf_header(gguf_path)
            self.assertEqual(hdr.architecture, "gptoss")
            self.assertTrue(hdr.is_moe)
            self.assertEqual(hdr.n_layers, 36)
            self.assertEqual(hdr.n_experts, 128)
            self.assertEqual(hdr.top_k, 4)
            self.assertEqual(hdr.recommended_format, "HQGOE001")
            self.assertTrue(hdr.supported_for_pack)

            tok = GgufTokenizer(
                model_type="gpt2",
                tokens=["!", "Ġhi", "<|endoftext|>", "<|return|>", "<|call|>", "<|start|>", "<|end|>", "<|message|>", "<|channel|>"],
                token_types=[1, 1, 3, 3, 3, 3, 3, 3, 3],
                eos_token_id=2,
                add_bos_token=False,
                architecture="gptoss",
                model_name="gpt-oss-120b",
            )
            self.assertEqual(tok.detect_chat_style(), "harmony")
            self.assertEqual(set(tok.stop_token_ids), {2, 3, 4})
            rendered = tok.format_chat_prompt([{"role": "user", "content": "hi"}])
            self.assertEqual(
                rendered,
                "<|start|>system<|message|>Reasoning: low<|end|><|start|>user<|message|>hi<|end|><|start|>assistant",
            )
            # Regression check: GPT-2 pre-tokenizer regex must NEVER drop underscores or punctuation!
            from harpq.gguf_tokenizer import _GPT2_PRETOK_RE
            sample = "def binary_search_v2(arr_in, target_x): return __init__ # çğışöü 12345\n"
            self.assertEqual("".join(_GPT2_PRETOK_RE.findall(sample)), sample)

    def test_hqgoe001_inspect_verify_tamper_and_small_pc_planning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pack_dir = Path(td) / "gptoss.hqgoe"
            _write_synthetic_hqgoe001_pack(pack_dir, n_layers=2, n_experts=4)

            info = inspect_model_pack(pack_dir)
            self.assertEqual(info.format, "HQGOE001")
            self.assertEqual(info.engine_binary_name, "harpq_run_gptoss")
            self.assertEqual(info.n_layers, 2)
            self.assertEqual(info.n_experts, 4)
            self.assertEqual(info.available_stages, [0, 1])
            self.assertTrue(info.has_tokenizer)

            rep = verify_model_pack(pack_dir, deep=True)
            self.assertTrue(rep.verified)
            self.assertEqual(rep.trunk_sections_checked, 2)
            self.assertEqual(rep.packets_checked, 16)
            self.assertEqual(rep.errors, [])

            fake_host = HostResources(
                platform_name="Linux",
                machine="x86_64",
                total_ram_gb=16.0,
                available_ram_gb=12.0,
                free_disk_gb=200.0,
                cuda_available=True,
                io_uring_available=True,
                gpu_name="RTX 4090",
                gpu_total_vram_gb=24.0,
                gpu_free_vram_gb=24.0,
            )
            for req_mode in ("resident_p2", "paged_p2", "paged_p1", "paged_prog_p1_p2"):
                plan = plan_execution(
                    pack_dir,
                    vram_budget="8G",
                    mode=req_mode,
                    host=fake_host,
                    require_binary=False,
                )
                self.assertEqual(plan.binary_name, "harpq_run_gptoss")
                self.assertEqual(plan.engine_mode, req_mode)
                self.assertIn("--mode", plan.engine_args)

            # 1-bit tamper in experts_s1.bin must be caught by verify_model_pack
            s1_path = pack_dir / "experts_s1.bin"
            raw = bytearray(s1_path.read_bytes())
            raw[64 + 10] ^= 0x01
            s1_path.write_bytes(bytes(raw))
            bad_rep = verify_model_pack(pack_dir, deep=True)
            self.assertFalse(bad_rep.verified)
            self.assertTrue(any("CRC32C mismatch" in e for e in bad_rep.errors))


if __name__ == "__main__":
    unittest.main()
