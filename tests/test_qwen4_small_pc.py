"""Deterministic unit tests for Qwen4-35B-A3B (qwen4exp / HQQW4001) packer, verifier, and planner."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from harpq.gguf_tokenizer import inspect_gguf_header
from harpq.model_runtime import (
    HostResources,
    inspect_model_pack,
    plan_execution,
    verify_model_pack,
)
from harpq.packers.qwen4_moe import (
    ALIGN,
    HQQW4_MAGIC,
    HQMTP4_MAGIC,
    pack_qwen4_gguf,
    quantize_q8_128_np,
)


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_str(k: str, v: str) -> bytes:
    return _pack_gguf_str(k) + struct.pack("<I", 8) + _pack_gguf_str(v)


def _kv_u32(k: str, v: int) -> bytes:
    return _pack_gguf_str(k) + struct.pack("<II", 4, v)


def _kv_f32(k: str, v: float) -> bytes:
    return _pack_gguf_str(k) + struct.pack("<If", 6, float(v))


def _kv_arr_u32(k: str, vals: list[int]) -> bytes:
    body = struct.pack(f"<{len(vals)}I", *vals)
    return _pack_gguf_str(k) + struct.pack("<IIQ", 9, 4, len(vals)) + body


def _kv_arr_u64(k: str, vals: list[int]) -> bytes:
    body = struct.pack(f"<{len(vals)}Q", *vals)
    return _pack_gguf_str(k) + struct.pack("<IIQ", 9, 10, len(vals)) + body


def _kv_arr_str(k: str, vals: list[str]) -> bytes:
    body = b"".join(_pack_gguf_str(v) for v in vals)
    return _pack_gguf_str(k) + struct.pack("<IIQ", 9, 8, len(vals)) + body


def _kv_arr_i32(k: str, vals: list[int]) -> bytes:
    body = struct.pack(f"<{len(vals)}i", *vals)
    return _pack_gguf_str(k) + struct.pack("<IIQ", 9, 5, len(vals)) + body


def _kv_arr_f32(k: str, vals: list[float]) -> bytes:
    body = struct.pack(f"<{len(vals)}f", *vals)
    return _pack_gguf_str(k) + struct.pack("<IIQ", 9, 6, len(vals)) + body


def build_synthetic_qwen4_gguf(out_path: Path, *, with_mtp: bool = True, seed: int = 202612) -> Path:
    """Create a valid minimal qwen4exp GGUF (4 layers: 3 DeltaNet + 1 QSA + blk.1 PLE + optional blk.4 MTP)."""
    rng = np.random.default_rng(seed)

    n_layers = 4
    hidden = 256
    hc = 4
    hc_dim = hc * hidden  # 1024
    hc_lr = 128
    vocab = 256
    n_heads = 4
    n_kv_heads = 2
    head_dim = 256
    rope_dims = 64
    idx_n_heads = 4
    idx_head_dim = 128
    idx_top_k = 16
    idx_kpool = 4
    ssm_k_heads = 2
    ssm_v_heads = 4
    ssm_d = 128
    ssm_conv = 4
    conv_dim = 2 * ssm_k_heads * ssm_d + ssm_v_heads * ssm_d  # 1024
    val_dim = ssm_v_heads * ssm_d  # 512
    n_experts = 16
    top_k = 8
    exp_inter = 128
    shared_inter = 128
    ple_layer = 1
    ple_ngram = 3
    ple_hpn = 1  # (3-1)*1 = 2 heads x 128 = 256 == hidden!
    ple_n_heads = (ple_ngram - 1) * ple_hpn
    ple_head_dim = 128
    ple_conv_k = 4
    ple_rows = 512

    n_all = n_layers + (1 if with_mtp else 0)
    compress_ratios = [0, 0, 0, idx_kpool] + ([idx_kpool] if with_mtp else [])

    toks = [f"<t{i}>" for i in range(vocab)]
    toks[0] = "<unk>"
    toks[1] = "<|endoftext|>"
    toks[2] = "Hello"
    toks[3] = " world"
    tok_types = [1] * vocab
    tok_scores = [0.0] * vocab

    kvs = [
        _kv_str("general.architecture", "qwen4exp"),
        _kv_str("general.name", "Qwen4-Synthetic-Test"),
        _kv_u32("general.alignment", 32),
        _kv_u32("qwen4exp.block_count", n_all),
        _kv_u32("qwen4exp.context_length", 4096),
        _kv_u32("qwen4exp.feed_forward_length", exp_inter),
        _kv_u32("qwen4exp.nextn_predict_layers", 1 if with_mtp else 0),
        _kv_u32("qwen4exp.embedding_length", hidden),
        _kv_u32("qwen4exp.hyper_connection.count", hc),
        _kv_u32("qwen4exp.hyper_connection.low_rank", hc_lr),
        _kv_u32("qwen4exp.full_attention_interval", 4),
        _kv_u32("qwen4exp.attention.head_count", n_heads),
        _kv_u32("qwen4exp.attention.head_count_kv", n_kv_heads),
        _kv_u32("qwen4exp.attention.key_length", head_dim),
        _kv_u32("qwen4exp.attention.value_length", head_dim),
        _kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
        _kv_u32("qwen4exp.rope.dimension_count", rope_dims),
        _kv_f32("qwen4exp.rope.freq_base", 10000000.0),
        _kv_arr_u32("qwen4exp.rope.dimension_sections", [11, 11, 10, 0]),
        _kv_u32("qwen4exp.attention.indexer.head_count", idx_n_heads),
        _kv_u32("qwen4exp.attention.indexer.key_length", idx_head_dim),
        _kv_u32("qwen4exp.attention.indexer.top_k", idx_top_k),
        _kv_arr_u32("qwen4exp.attention.compress_ratios", compress_ratios),
        _kv_u32("qwen4exp.ssm.conv_kernel", ssm_conv),
        _kv_u32("qwen4exp.ssm.inner_size", val_dim),
        _kv_u32("qwen4exp.ssm.state_size", ssm_d),
        _kv_u32("qwen4exp.ssm.time_step_rank", ssm_v_heads),
        _kv_u32("qwen4exp.ssm.group_count", ssm_k_heads),
        _kv_u32("qwen4exp.expert_count", n_experts),
        _kv_u32("qwen4exp.expert_used_count", top_k),
        _kv_u32("qwen4exp.expert_feed_forward_length", exp_inter),
        _kv_u32("qwen4exp.expert_shared_feed_forward_length", shared_inter),
        _kv_arr_u32("qwen4exp.ple.layers", [ple_layer]),
        _kv_u32("qwen4exp.ple.ngram_size", ple_ngram),
        _kv_u32("qwen4exp.ple.heads_per_ngram", ple_hpn),
        _kv_u32("qwen4exp.ple.conv_kernel", ple_conv_k),
        _kv_u32("qwen4exp.ple.eos_token_id", 1),
        _kv_u32("qwen4exp.embedding_length_per_layer_input", ple_head_dim),
        _kv_arr_u64("qwen4exp.ple.layer_multipliers", [2654435761, 40503, 11400714819323198485]),
        _kv_arr_u64("qwen4exp.ple.head_offsets", [0, 256]),
        _kv_arr_u64("qwen4exp.ple.head_vocab_sizes", [256, 256]),
        _kv_str("tokenizer.ggml.model", "gpt2"),
        _kv_arr_str("tokenizer.ggml.tokens", toks),
        _kv_arr_str("tokenizer.ggml.merges", []),
        _kv_arr_f32("tokenizer.ggml.scores", tok_scores),
        _kv_arr_i32("tokenizer.ggml.token_type", tok_types),
        _kv_u32("tokenizer.ggml.eos_token_id", 1),
        _kv_u32("tokenizer.ggml.bos_token_id", 1),
    ]

    tensors: list[tuple[str, tuple[int, ...], np.ndarray]] = []

    def add_f32(name: str, gguf_dims: tuple[int, ...], scale: float = 0.05, bias: float = 0.0) -> None:
        shape = tuple(reversed(gguf_dims))
        arr = (rng.standard_normal(shape) * scale + bias).astype(np.float32)
        tensors.append((name, gguf_dims, np.ascontiguousarray(arr)))

    add_f32("token_embd.weight", (hidden, vocab), 0.1)
    add_f32("output.weight", (hidden, vocab), 0.05)
    add_f32("output_hc_norm.weight", (hidden, hc), 0.05, 1.0)
    add_f32("output_hc_down.weight", (hc_dim, hc_lr), 0.05)
    add_f32("output_hc_up.weight", (hc_lr, hc_dim), 0.05)
    add_f32("per_layer_token_embd.weight", (ple_head_dim, ple_rows), 0.05)

    for il in range(n_all):
        is_linear = (il < n_layers) and ((il + 1) % 4 != 0)
        add_f32(f"blk.{il}.hc_attn_norm.weight", (hidden, hc), 0.05, 1.0)
        add_f32(f"blk.{il}.hc_attn_down_inject.weight", (hc_dim, hc_lr + hc), 0.05)
        add_f32(f"blk.{il}.hc_attn_up.weight", (hc_lr, hc_dim), 0.05)
        add_f32(f"blk.{il}.hc_ffn_norm.weight", (hidden, hc), 0.05, 1.0)
        add_f32(f"blk.{il}.hc_ffn_down_inject.weight", (hc_dim, hc_lr + hc), 0.05)
        add_f32(f"blk.{il}.hc_ffn_up.weight", (hc_lr, hc_dim), 0.05)

        if is_linear:
            add_f32(f"blk.{il}.attn_qkv_gate.weight", (hidden, conv_dim + val_dim), 0.05)
            add_f32(f"blk.{il}.ssm_conv1d.weight", (ssm_conv, conv_dim), 0.05)
            add_f32(f"blk.{il}.ssm_dt.bias", (ssm_v_heads,), 0.1, -0.5)
            add_f32(f"blk.{il}.ssm_a", (ssm_v_heads,), 0.05, -0.5)
            add_f32(f"blk.{il}.ssm_beta_alpha.weight", (hidden, 2 * ssm_v_heads), 0.05)
            add_f32(f"blk.{il}.ssm_norm.weight", (ssm_d,), 0.05, 1.0)
            add_f32(f"blk.{il}.ssm_out.weight", (val_dim, hidden), 0.05)
        else:
            add_f32(f"blk.{il}.attn_q.weight", (hidden, n_heads * 2 * head_dim), 0.05)
            add_f32(f"blk.{il}.attn_k.weight", (hidden, n_kv_heads * head_dim), 0.05)
            add_f32(f"blk.{il}.attn_v.weight", (hidden, n_kv_heads * head_dim), 0.05)
            add_f32(f"blk.{il}.attn_output.weight", (n_heads * head_dim, hidden), 0.05)
            add_f32(f"blk.{il}.attn_q_norm.weight", (head_dim,), 0.05, 1.0)
            add_f32(f"blk.{il}.attn_k_norm.weight", (head_dim,), 0.05, 1.0)
            add_f32(f"blk.{il}.indexer.q_proj.weight", (hidden, idx_n_heads * idx_head_dim), 0.05)
            add_f32(f"blk.{il}.indexer.k_proj.weight", (hidden, idx_head_dim), 0.05)
            add_f32(f"blk.{il}.indexer.q_norm.weight", (idx_head_dim,), 0.05, 1.0)
            add_f32(f"blk.{il}.indexer.k_norm.weight", (idx_head_dim,), 0.05, 1.0)

        if il == ple_layer:
            add_f32(f"blk.{il}.ple_key.weight", (hidden, hc_dim), 0.05)
            add_f32(f"blk.{il}.ple_value.weight", (hidden, hidden), 0.05)
            add_f32(f"blk.{il}.ple_norm_key.weight", (hidden, hc), 0.05, 1.0)
            add_f32(f"blk.{il}.ple_norm_query.weight", (hidden, hc), 0.05, 1.0)
            add_f32(f"blk.{il}.ple_norm_conv.weight", (hidden, hc), 0.05, 1.0)
            add_f32(f"blk.{il}.ple_conv1d.weight", (ple_conv_k, 1, hc_dim), 0.05)

        add_f32(f"blk.{il}.ffn_gate_inp.weight", (hidden, n_experts), 0.05)
        add_f32(f"blk.{il}.ffn_gate_exps.weight", (hidden, exp_inter, n_experts), 0.05)
        add_f32(f"blk.{il}.ffn_up_exps.weight", (hidden, exp_inter, n_experts), 0.05)
        add_f32(f"blk.{il}.ffn_down_exps.weight", (exp_inter, hidden, n_experts), 0.05)
        add_f32(f"blk.{il}.ffn_gate_inp_shexp.weight", (hidden,), 0.05)
        add_f32(f"blk.{il}.ffn_gate_shexp.weight", (hidden, shared_inter), 0.05)
        add_f32(f"blk.{il}.ffn_up_shexp.weight", (hidden, shared_inter), 0.05)
        add_f32(f"blk.{il}.ffn_down_shexp.weight", (shared_inter, hidden), 0.05)

        if il >= n_layers:
            add_f32(f"blk.{il}.nextn.eh_proj.weight", (2 * hidden, hidden), 0.05)
            add_f32(f"blk.{il}.nextn.enorm.weight", (hidden,), 0.05, 1.0)
            add_f32(f"blk.{il}.nextn.hnorm.weight", (hc_dim,), 0.05, 1.0)
            add_f32(f"blk.{il}.nextn.hc_head_norm.weight", (hidden, hc), 0.05, 1.0)
            add_f32(f"blk.{il}.nextn.hc_head_down.weight", (hc_dim, hc_lr), 0.05)
            add_f32(f"blk.{il}.nextn.hc_head_up.weight", (hc_lr, hc_dim), 0.05)

    # Assemble GGUF v3 file
    hdr = bytearray()
    hdr += b"GGUF"
    hdr += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for item in kvs:
        hdr += item

    rel_off = 0
    data_chunks: list[bytes] = []
    for name, dims, arr in tensors:
        hdr += _pack_gguf_str(name)
        hdr += struct.pack("<I", len(dims))
        hdr += struct.pack(f"<{len(dims)}Q", *dims)
        hdr += struct.pack("<IQ", 0, rel_off)  # ttype 0 = F32
        raw = arr.tobytes()
        data_chunks.append(raw)
        pad = ((len(raw) + 31) & ~31) - len(raw)
        if pad:
            data_chunks.append(b"\x00" * pad)
        rel_off += len(raw) + pad

    pad_hdr = ((len(hdr) + 31) & ~31) - len(hdr)
    if pad_hdr:
        hdr += b"\x00" * pad_hdr

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(hdr)
        for ch in data_chunks:
            f.write(ch)
    return out_path


class Qwen4SmallPcTests(unittest.TestCase):
    def test_q8_128_roundtrip_accuracy(self) -> None:
        rng = np.random.default_rng(42)
        w = (rng.standard_normal((260, 512)) * 0.25).astype(np.float32)
        sc_u16, qi8 = quantize_q8_128_np(w)
        self.assertEqual(sc_u16.shape, (260, 4))
        self.assertEqual(qi8.shape, (260, 512))
        sc = sc_u16.view(np.float16).astype(np.float32)[:, :, None]
        recon = (qi8.reshape(260, 4, 128).astype(np.float32) * sc).reshape(260, 512)
        rel_err = float(np.linalg.norm(w - recon) / np.linalg.norm(w))
        self.assertLess(rel_err, 0.01)

    def test_pack_verify_tamper_and_plan_qwen4(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gguf = build_synthetic_qwen4_gguf(root / "qwen4_synth.gguf", with_mtp=True)

            # 1. GGUF header inspection recognizes qwen4exp -> HQQW4001
            hdr = inspect_gguf_header(gguf)
            self.assertEqual(hdr.architecture, "qwen4exp")
            self.assertTrue(hdr.is_moe)
            self.assertTrue(hdr.supported_for_pack)
            self.assertEqual(hdr.recommended_format, "HQQW4001")

            # 2. Full CPU pack -> HQQW4001 + HQMTP401 + copied PLE table
            pack_dir = root / "pack_qwen4"
            manifest = pack_qwen4_gguf(
                gguf_path=gguf,
                out_dir=pack_dir,
                ple_mode="copy",
                stages=2,
                use_cuda=False,
            )
            self.assertEqual(manifest["format"], "HQQW4001")
            self.assertTrue(manifest["has_mtp"])
            self.assertEqual(manifest["n_linear_layers"], 3)
            self.assertEqual(manifest["n_full_layers"], 1)
            self.assertEqual(manifest["ple"]["layer_id"], 1)

            # Verify 4096B alignment & binary magics
            trunk_bytes = (pack_dir / "trunk_qwen4.bin").read_bytes()
            self.assertEqual(len(trunk_bytes) % ALIGN, 0)
            self.assertEqual(trunk_bytes[:8], HQQW4_MAGIC)
            mtp_bytes = (pack_dir / "mtp_qwen4.bin").read_bytes()
            self.assertEqual(len(mtp_bytes) % ALIGN, 0)
            self.assertEqual(mtp_bytes[:8], HQMTP4_MAGIC)

            # 3. inspect_model_pack & deep CRC32C verify
            info = inspect_model_pack(pack_dir)
            self.assertEqual(info.format, "HQQW4001")
            self.assertEqual(info.engine_binary_name, "harpq_run_qwen4")
            self.assertTrue(info.has_tokenizer)

            rep = verify_model_pack(pack_dir, deep=True)
            self.assertTrue(rep.verified, rep.errors)
            self.assertEqual(rep.trunk_sections_checked, 64)
            self.assertEqual(rep.packets_checked, 4 * 16 * 2)

            # 4. Execution planning across 8G, 12G, and 24G @ 450K context!
            host = HostResources(
                platform_name="Linux",
                machine="x86_64",
                total_ram_gb=32.0,
                available_ram_gb=24.0,
                free_disk_gb=200.0,
                cuda_available=True,
                io_uring_available=True,
                gpu_name="NVIDIA GeForce RTX 4090",
                gpu_total_vram_gb=24.0,
                gpu_free_vram_gb=23.5,
            )
            plan_450k = plan_execution(
                pack_dir,
                vram_budget="24G",
                max_seq=450560,
                mode="auto",
                ple_table="/tmp/ngram.gguf",
                mtp=3,
                ngram_lookup=True,
                trunk_prefix=2,
                host=host,
                require_binary=False,
            )
            self.assertEqual(plan_450k.binary_name, "harpq_run_qwen4")
            self.assertIn("--max-seq", plan_450k.engine_args)
            self.assertIn("450560", plan_450k.engine_args)
            self.assertIn("--ple-table", plan_450k.engine_args)
            self.assertIn("--mtp", plan_450k.engine_args)
            self.assertIn("--ngram-lookup", plan_450k.engine_args)
            self.assertIn("--trunk-prefix", plan_450k.engine_args)

            # 4b. 1M native context planning with rht2 + CUDA VMM (--kv-grow) + DFlash2 + PLE cache
            plan_1m = plan_execution(
                pack_dir,
                vram_budget="24G",
                max_seq=1048576,
                mode="auto",
                kv_quant="rht2",
                kv_grow=True,
                ple_cache_mb=64,
                mtp_tau=0.65,
                dflash2_dir="/tmp/dflash2_qwen4",
                ngram_lookup=True,
                host=host,
                require_binary=False,
            )
            self.assertEqual(plan_1m.max_seq, 1048576)
            self.assertIn("--kv-quant", plan_1m.engine_args)
            self.assertIn("rht2", plan_1m.engine_args)
            self.assertIn("--kv-grow", plan_1m.engine_args)
            self.assertIn("--ple-cache-mb", plan_1m.engine_args)
            self.assertIn("64", plan_1m.engine_args)
            self.assertIn("--dflash2-dir", plan_1m.engine_args)
            self.assertIn("/tmp/dflash2_qwen4", plan_1m.engine_args)
            self.assertNotIn("--mtp", plan_1m.engine_args)
            self.assertLess(plan_1m.estimated_kv_gb, plan_450k.estimated_kv_gb)

            # 5. Tamper resilience: flipping 1 bit in experts_s1.bin MUST fail CRC32C check
            s1_path = pack_dir / "experts_s1.bin"
            raw = bytearray(s1_path.read_bytes())
            raw[100] ^= 0x01
            s1_path.write_bytes(raw)
            rep_bad = verify_model_pack(pack_dir, deep=True)
            self.assertFalse(rep_bad.verified)
            self.assertTrue(any("CRC32C mismatch" in e for e in rep_bad.errors))

    def test_think_tags_preserved_and_aborted_stream_drains_cleanly(self) -> None:
        import io
        import json
        from types import SimpleNamespace
        from harpq.engine_session import NativeEngineSession
        from harpq.gguf_tokenizer import GgufTokenizer

        tok = GgufTokenizer(
            model_type="gpt2",
            model_name="qwen4-test",
            tokens=[
                "<|endoftext|>",
                "<think>",
                "</think>",
                "A",
                "B",
                "C",
                "D",
                "<tool_call>",
                "</tool_call>",
                "<tool_response>",
                "</tool_response>",
                "<|im_start|>",
                "<|im_end|>",
            ],
            token_types=[3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3],
            merges=[],
            scores=None,
            bos_token_id=0,
            eos_token_id=0,
            add_bos_token=False,
        )
        # Reasoning and tool boundary markers stay visible while chat/EOS control tokens stay suppressed
        self.assertEqual(tok.decode([0, 1, 3, 2, 4, 0], skip_special_tokens=True), "<think>A</think>B")
        self.assertEqual(
            tok.decode([11, 1, 3, 2, 7, 4, 8, 9, 5, 10, 12], skip_special_tokens=True),
            "<think>A</think><tool_call>B</tool_call><tool_response>C</tool_response>",
        )

        class _FakeProc:
            def __init__(self) -> None:
                self._buf = io.StringIO()
                self._req_idx = 0
                self.stdout = self._buf
                self.stderr = io.StringIO()
                self.stdin = self

            def poll(self) -> None:
                return None

            def write(self, line: str) -> int:
                if line.startswith("REQ "):
                    req_id = line.split()[1]
                    self._req_idx += 1
                    pos = self._buf.tell()
                    self._buf.seek(0, io.SEEK_END)
                    toks = [3, 4, 5] if self._req_idx == 1 else [6]
                    for step, tid in enumerate(toks):
                        self._buf.write(json.dumps({"event": "token", "id": req_id, "token_id": tid, "step": step}) + "\n")
                    self._buf.write(
                        json.dumps({
                            "event": "done",
                            "id": req_id,
                            "prompt_tokens": 1,
                            "gen_tokens": len(toks),
                            "finish_reason": "stop",
                        }) + "\n"
                    )
                    self._buf.seek(pos)
                return len(line)

            def flush(self) -> None:
                pass

            def wait(self, timeout: float | None = None) -> int:
                return 0

            def close(self) -> None:
                pass

        plan = SimpleNamespace(
            pack_info=SimpleNamespace(pack_dir=Path("/tmp"), format="HQQW4001", model_name="qwen4-test"),
            binary_name="harpq_run_qwen4",
            binary_path=Path("/tmp/fake_harpq_run_qwen4"),
            engine_mode="resident_p2",
            vram_budget_gb=24.0,
            max_seq=1024,
            engine_args=[],
        )
        sess = NativeEngineSession(plan, tok)  # type: ignore[arg-type]
        sess._proc = _FakeProc()  # type: ignore[assignment]

        # Abort request 1 after 1 token (simulates SSE client disconnect)
        gen = sess.generate_stream(prompt_ids=[3], max_tokens=3)
        delta1, res1 = next(gen)
        self.assertEqual(delta1, "A")
        self.assertIsNone(res1)
        gen.close()

        # Request 2 MUST receive ONLY its own token ("D"), with zero bleed-over from request 1
        res2 = sess.generate(prompt_ids=[3], max_tokens=3)
        self.assertEqual(res2.text, "D")
        self.assertEqual(res2.token_ids, [6])
        sess._proc = None


if __name__ == "__main__":
    unittest.main()
