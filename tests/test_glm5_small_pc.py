"""Unit tests for HARP-Q HQGLM001 (GLM-5.3 744B glm-dsa MoE + Matrix-Absorbed MLA) support."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from harpq.cli import main as cli_main
from harpq.gguf_tokenizer import GgufTokenizer, TOKENIZER_FILENAME, inspect_gguf_header
from harpq.integrity import crc32c
from harpq.model_runtime import (
    HostResources,
    PreflightError,
    inspect_model_pack,
    plan_execution,
    verify_model_pack,
)

ALIGN = 4096


def _align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def _write_minimal_glm_dsa_gguf(path: Path) -> None:
    """Create a minimal valid GGUF v3 header for glm-dsa (GLM-5.3 architecture)."""
    def w_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, w_str("glm-dsa")),
        ("general.name", 8, w_str("Glm-5.3")),
        ("glm-dsa.block_count", 4, struct.pack("<I", 79)),
        ("glm-dsa.nextn_predict_layers", 4, struct.pack("<I", 1)),
        ("glm-dsa.leading_dense_block_count", 4, struct.pack("<I", 3)),
        ("glm-dsa.embedding_length", 4, struct.pack("<I", 6144)),
        ("glm-dsa.feed_forward_length", 4, struct.pack("<I", 12288)),
        ("glm-dsa.expert_feed_forward_length", 4, struct.pack("<I", 2048)),
        ("glm-dsa.attention.head_count", 4, struct.pack("<I", 64)),
        ("glm-dsa.attention.head_count_kv", 4, struct.pack("<I", 1)),
        ("glm-dsa.expert_count", 4, struct.pack("<I", 256)),
        ("glm-dsa.expert_used_count", 4, struct.pack("<I", 8)),
        ("glm-dsa.vocab_size", 4, struct.pack("<I", 154880)),
        ("tokenizer.ggml.model", 8, w_str("gpt2")),
    ]
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, len(kvs))
    for k, vt, payload in kvs:
        buf += w_str(k)
        buf += struct.pack("<I", vt)
        buf += payload
    path.write_bytes(buf)


def _build_synthetic_hqglm001_pack(root: Path, *, large_manifest_override: bool = False) -> Path:
    """Create a valid 4096B-aligned HQGLM001 pack with CRC32C-checked trunk & expert packets."""
    root.mkdir(parents=True, exist_ok=True)
    n_dense = 1
    n_moe = 2
    n_layers = n_dense + n_moe
    hidden = 256
    dense_inter = 256
    exp_inter = 128
    shared_inter = 128
    n_heads = 4
    q_lora = 128
    kv_lora = 128
    qk_nope = 64
    qk_nope_pad = 128
    qk_rope = 64
    v_head = 128
    kv_a_pad = 256
    n_experts = 8
    top_k = 4
    vocab = 256
    emb_row_align = 4096
    max_rht_cols = 512

    g_sc = exp_inter * (hidden // 128) * 2
    g_st = exp_inter * (hidden // 4)
    d_sc = hidden * (exp_inter // 128) * 2
    d_st = hidden * (exp_inter // 4)
    s0_pay = 2 * (g_sc + g_st) + (d_sc + d_st)
    s1_pay = 2 * g_st + d_st
    s0_pkt = _align_up(64 + s0_pay)
    s1_pkt = _align_up(64 + s1_pay)

    # Trunk with 2 + n_dense*13 + n_moe*15 = 45 sections
    n_sections = 2 + n_dense * 13 + n_moe * 15
    hdr_size = 156
    header_bytes = _align_up(hdr_size + n_sections * 24)
    trunk_path = root / "trunk_glm5.bin"
    sec_meta = []
    with trunk_path.open("wb") as ft:
        ft.write(b"\x00" * header_bytes)
        cur_off = header_bytes
        for sidx in range(n_sections):
            blob = bytes([(sidx * 17 + j) & 0xFF for j in range(128)])
            sc = crc32c(blob)
            ft.write(blob)
            pad = _align_up(len(blob)) - len(blob)
            if pad:
                ft.write(b"\x00" * pad)
            sec_meta.append((cur_off, len(blob), sc))
            cur_off += len(blob) + pad

        hdr = bytearray(header_bytes)
        hdr_fmt = "<8sIIIIIIIIIIIIIIIIIIIIIIffffIIIIIIIIIII"
        assert struct.calcsize(hdr_fmt) == hdr_size
        struct.pack_into(
            hdr_fmt,
            hdr,
            0,
            b"HQGLM001",
            1,
            n_layers,
            n_dense,
            n_moe,
            hidden,
            dense_inter,
            exp_inter,
            shared_inter,
            n_heads,
            q_lora,
            kv_lora,
            qk_nope,
            qk_nope_pad,
            qk_rope,
            v_head,
            kv_a_pad,
            n_experts,
            top_k,
            vocab,
            emb_row_align,
            max_rht_cols,
            1,
            1e-5,
            8000000.0,
            2.5,
            0.0625,
            s0_pkt,
            s1_pkt,
            3, 2, 3, 3, 3, 2, 2, 3,
            n_sections,
        )
        for si, (soff, snb, scrc) in enumerate(sec_meta):
            struct.pack_into("<QQII", hdr, hdr_size + si * 24, soff, snb, scrc, 0)
        ft.seek(0)
        ft.write(hdr)

    (root / "rht_signs.bin").write_bytes(b"\x01" * max_rht_cols)
    (root / "token_embd_f16.bin").write_bytes(b"\x00" * (vocab * emb_row_align))

    # Write experts_s0.bin and experts_s1.bin with exact layer = n_dense + moe_idx
    with (root / "experts_s0.bin").open("wb") as f0, (root / "experts_s1.bin").open("wb") as f1:
        for m_idx in range(n_moe):
            l = n_dense + m_idx
            for e in range(n_experts):
                gid = m_idx * n_experts + e
                p0 = bytes([(gid + j) & 0xFF for j in range(s0_pay)])
                p1 = bytes([(gid * 3 + j) & 0xFF for j in range(s1_pay)])
                h0 = struct.pack("<4sIIIIII", b"HQE0", gid, l, e, 0, s0_pay, crc32c(p0)) + b"\x00" * 36
                h1 = struct.pack("<4sIIIIII", b"HQE1", gid, l, e, 1, s1_pay, crc32c(p1)) + b"\x00" * 36
                f0.write(h0 + p0 + b"\x00" * (s0_pkt - 64 - s0_pay))
                f1.write(h1 + p1 + b"\x00" * (s1_pkt - 64 - s1_pay))

    manifest = {
        "format": "HQGLM001",
        "version": 1,
        "architecture": "glm-dsa",
        "model_name": "GLM-5.3-744B" if large_manifest_override else "Mini-GLM5",
        "n_layers": 78 if large_manifest_override else n_layers,
        "n_dense_layers": 3 if large_manifest_override else n_dense,
        "n_moe_layers": 75 if large_manifest_override else n_moe,
        "hidden": 6144 if large_manifest_override else hidden,
        "dense_inter": 12288 if large_manifest_override else dense_inter,
        "exp_inter": 2048 if large_manifest_override else exp_inter,
        "n_heads": 64 if large_manifest_override else n_heads,
        "q_lora_rank": 2048 if large_manifest_override else q_lora,
        "kv_lora_rank": 512 if large_manifest_override else kv_lora,
        "qk_nope_dim": 192 if large_manifest_override else qk_nope,
        "qk_rope_dim": 64 if large_manifest_override else qk_rope,
        "v_head_dim": 256 if large_manifest_override else v_head,
        "n_experts": 256 if large_manifest_override else n_experts,
        "top_k": 8 if large_manifest_override else top_k,
        "vocab": 154880 if large_manifest_override else vocab,
        "exp_s0_pkt_bytes": 10031104 if large_manifest_override else s0_pkt,
        "exp_s1_pkt_bytes": 9441280 if large_manifest_override else s1_pkt,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (root / TOKENIZER_FILENAME).write_text(
        json.dumps(
            {
                "version": 1,
                "model_type": "gpt2",
                "model_name": "Glm-5.3",
                "tokens": ["<|endoftext|>", "[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<think>", "</think>"],
                "token_types": [3, 3, 3, 3, 3, 3, 3, 3],
                "merges": [],
                "bos_token_id": 2,
                "eos_token_id": 0,
            }
        ),
        encoding="utf-8",
    )
    return root


class Glm5SmallPcTest(unittest.TestCase):
    def test_gguf_header_detects_glm_dsa_as_hqglm001(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "GLM-5.3-UD-IQ4_XS-00001-of-00009.gguf"
            _write_minimal_glm_dsa_gguf(gguf)
            info = inspect_gguf_header(gguf)
            self.assertEqual(info.architecture, "glm-dsa")
            self.assertTrue(info.is_moe)
            self.assertEqual(info.n_experts, 256)
            self.assertEqual(info.top_k, 8)
            self.assertEqual(info.recommended_format, "HQGLM001")
            self.assertTrue(info.supported_for_pack)

            # Verify CLI dry-run routes to pack_glm5_moe_gguf_to_hqsp.py
            out_dir = Path(td) / "out"
            rc = cli_main(["pack", str(gguf), "--output", str(out_dir), "--dry-run"])
            self.assertEqual(rc, 0)

    def test_glm5_chat_template_detection_and_formatting(self) -> None:
        tok = GgufTokenizer(
            model_type="gpt2",
            model_name="Glm-5.3",
            tokens=["<|endoftext|>", "[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<think>", "</think>", "hi"],
            token_types=[3, 3, 3, 3, 3, 3, 3, 3, 1],
            merges=[],
            bos_token_id=2,
            eos_token_id=0,
        )
        self.assertEqual(tok.detect_chat_style(), "glm5")
        self.assertIn(4, tok.stop_token_ids)  # <|user|> ends GLM-5 assistant turns cleanly
        prompt = tok.format_chat_prompt([{"role": "user", "content": "Hello GLM-5.3"}])
        self.assertEqual(
            prompt,
            "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Hello GLM-5.3<|assistant|><think>",
        )

    def test_hqglm001_inspect_verify_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdir = _build_synthetic_hqglm001_pack(Path(td) / "mini_glm5")
            info = inspect_model_pack(pdir)
            self.assertEqual(info.format, "HQGLM001")
            self.assertEqual(info.engine_binary_name, "harpq_run_glm5")
            # Compressed MLA K=V cache: n_layers * (kv_lora + qk_rope) * 2 bytes/tok
            self.assertEqual(info.kv_bytes_per_token, 3 * (128 + 64) * 2)

            rep = verify_model_pack(pdir, deep=True)
            self.assertTrue(rep.verified, rep.errors)
            self.assertEqual(rep.trunk_sections_checked, 2 + 13 + 2 * 15)
            self.assertEqual(rep.packets_checked, 2 * 2 * 8)  # 2 stages * 2 moe layers * 8 experts

            # Flip 1 bit in experts_s1.bin payload -> CRC32C must catch it!
            s1_path = pdir / "experts_s1.bin"
            raw = bytearray(s1_path.read_bytes())
            raw[64 + 5] ^= 0x01
            s1_path.write_bytes(raw)
            bad = verify_model_pack(pdir, deep=True)
            self.assertFalse(bad.verified)
            self.assertTrue(any("CRC32C mismatch" in e for e in bad.errors))

    def test_hqglm001_small_pc_planner_16gb_and_24gb(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdir = _build_synthetic_hqglm001_pack(Path(td) / "mini_glm5")
            host = HostResources(
                platform_name="Linux",
                machine="x86_64",
                total_ram_gb=16.0,
                available_ram_gb=12.0,
                free_disk_gb=600.0,
                cuda_available=True,
                io_uring_available=True,
                gpu_name="RTX 4090",
                gpu_total_vram_gb=24.0,
                gpu_free_vram_gb=23.8,
            )
            plan_p2 = plan_execution(
                pdir, vram_budget="16G", mode="paged_p2", max_seq=2048, host=host, require_binary=False
            )
            self.assertEqual(plan_p2.binary_name, "harpq_run_glm5")
            self.assertEqual(plan_p2.engine_mode, "paged_p2")
            self.assertIn("--vram-expert-mb", plan_p2.engine_args)
            self.assertIn("--batch-prefill", plan_p2.engine_args)

            plan_prog = plan_execution(
                pdir, vram_budget="16G", mode="paged_prog_p1_p2", max_seq=2048, host=host, require_binary=False
            )
            self.assertEqual(plan_prog.engine_mode, "paged_prog_p1_p2")

            with self.assertRaises(PreflightError):
                plan_execution(pdir, vram_budget="16G", mode="prog_p2_hot_p3", host=host, require_binary=False)

    def test_hqmtp001_sidecar_header_and_runtime_contract(self) -> None:
        """Verify HQMTP001 binary header size (132 B) matches C++ MtpHeader and G75 flags exist."""
        mtp_hdr_fmt = "<8sIIIIIIIIIIIIIIIIffffIIIIIIIIIII"
        self.assertEqual(struct.calcsize(mtp_hdr_fmt), 132)

        packer_src = (
            Path(__file__).resolve().parents[1] / "src" / "harpq" / "packers" / "glm5_mtp.py"
        ).read_text(encoding="utf-8")
        self.assertIn(mtp_hdr_fmt, packer_src)
        self.assertIn('b"HQMTP001"', packer_src)
        self.assertIn("n_sections = 19", packer_src)
        self.assertIn('"<4sIIIIII"', packer_src)
        self.assertNotIn('"<4sIIIIQI"', packer_src)

        cu_src = (
            Path(__file__).resolve().parents[1] / "native" / "engines" / "harpq_run_glm5.cu"
        ).read_text(encoding="utf-8")
        self.assertIn("static_assert(sizeof(MtpHeader) == 132", cu_src)
        self.assertIn("MtpNormCatKernel", cu_src)
        self.assertIn("MoeSingleExpertMultiTokGateUpSiluG128Kernel", cu_src)
        self.assertIn("DevStageCtx", cu_src)
        for flag in ("--batch-prefill", "--peer-gpus", "--mtp-k", "--mtp-mode", "--mtp-pos-shift"):
            self.assertIn(flag, cu_src)
        # Ensure --serve-stdio accepts standard NativeEngineSession REQ/QUIT line protocol
        self.assertIn('if (line == "QUIT") break;', cu_src)
        self.assertIn('line.rfind("REQ ", 0) == 0', cu_src)
        self.assertNotIn('"message":"missing prompt_ids"', cu_src)

        # Ensure emb_done_ev prefill DMA hardening is present in MoE & gpt-oss engines
        for fname in ("harpq_run_moe.cu", "harpq_run_gptoss.cu"):
            src = (
                Path(__file__).resolve().parents[1] / "native" / "engines" / fname
            ).read_text(encoding="utf-8")
            self.assertIn("cudaEventSynchronize(emb_done_ev)", src, fname)
            self.assertIn("cudaEventRecord(emb_done_ev, stream)", src, fname)


if __name__ == "__main__":
    unittest.main()
