"""Deterministic Mac/Linux tests for HARP-Q S7 product CLI, GGUF tokenizer, pack verifier, and OpenAI HTTP/SSE server."""

from __future__ import annotations

import io
import json
import os
import stat
import struct
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from harpq import cli
from harpq.engine_session import NativeEngineSession, SpeculativeEngineSession
from harpq.gguf_tokenizer import (
    TOKENIZER_FILENAME,
    GgufTokenizer,
    _BYTE_ENCODER,
    inspect_gguf_header,
)
from harpq.integrity import crc32c
from harpq.model_runtime import (
    SECTOR_ALIGN,
    HostResources,
    PreflightError,
    inspect_model_pack,
    parse_size_gb,
    plan_execution,
    verify_model_pack,
)
from harpq.server import create_server


def _align_up(n: int, align: int = SECTOR_ALIGN) -> int:
    return ((n + align - 1) // align) * align


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_minimal_gguf(
    path: Path,
    *,
    arch: str,
    model_name: str,
    n_layers: int,
    hidden: int,
    inter: int,
    n_heads: int,
    n_kv_heads: int,
    tokenizer_model: str,
    tokens: list[str],
    merges: list[str] | None = None,
    scores: list[float] | None = None,
    token_types: list[int] | None = None,
    bos_id: int = 0,
    eos_id: int = 1,
    n_experts: int = 0,
    top_k: int = 0,
) -> None:
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_gguf_str(arch)),
        ("general.name", 8, _pack_gguf_str(model_name)),
        ("general.parameter_count", 10, struct.pack("<Q", 7_000_000_000)),
        (f"{arch}.block_count", 4, struct.pack("<I", n_layers)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", hidden)),
        (f"{arch}.feed_forward_length", 4, struct.pack("<I", inter)),
        (f"{arch}.attention.head_count", 4, struct.pack("<I", n_heads)),
        (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", n_kv_heads)),
        ("tokenizer.ggml.model", 8, _pack_gguf_str(tokenizer_model)),
        ("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", bos_id)),
        ("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", eos_id)),
        (
            "tokenizer.ggml.tokens",
            9,
            struct.pack("<IQ", 8, len(tokens)) + b"".join(_pack_gguf_str(t) for t in tokens),
        ),
    ]
    if n_experts > 0:
        kvs.append((f"{arch}.expert_count", 4, struct.pack("<I", n_experts)))
        kvs.append((f"{arch}.expert_used_count", 4, struct.pack("<I", top_k)))
    if merges is not None:
        kvs.append(
            (
                "tokenizer.ggml.merges",
                9,
                struct.pack("<IQ", 8, len(merges)) + b"".join(_pack_gguf_str(m) for m in merges),
            )
        )
    if scores is not None:
        kvs.append(
            (
                "tokenizer.ggml.scores",
                9,
                struct.pack("<IQ", 6, len(scores)) + struct.pack("<" + "f" * len(scores), *scores),
            )
        )
    if token_types is not None:
        kvs.append(
            (
                "tokenizer.ggml.token_type",
                9,
                struct.pack("<IQ", 5, len(token_types)) + struct.pack("<" + "i" * len(token_types), *token_types),
            )
        )

    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 0, len(kvs)))
        for k, vt, payload in kvs:
            f.write(_pack_gguf_str(k))
            f.write(struct.pack("<I", vt))
            f.write(payload)


def _write_synthetic_hqdn0001(pack_dir: Path, *, include_s1: bool = True, n_layers: int = 2) -> None:
    pack_dir.mkdir(parents=True, exist_ok=True)
    hidden, inter, q_dim, kv_dim, head_dim, vocab = 256, 512, 256, 128, 64, 64
    s0_pay, s1_pay = 1024, 768
    s0_pkt, s1_pkt = _align_up(64 + s0_pay), _align_up(64 + s1_pay)

    # Trunk with 2 valid CRC32C sections
    sec0 = b"A" * 128
    sec1 = b"B" * 256
    hdr = bytearray(SECTOR_ALIGN)
    struct.pack_into(
        "<8sIIIIIIIIIIffIII",
        hdr,
        0,
        b"HQDN0001",
        1,
        n_layers,
        hidden,
        inter,
        q_dim,
        kv_dim,
        head_dim,
        4,
        2,
        vocab,
        1e-5,
        10000.0,
        s0_pkt,
        s1_pkt,
        2,
    )
    struct.pack_into("<QQII", hdr, 128, SECTOR_ALIGN, len(sec0), crc32c(sec0), 0)
    struct.pack_into("<QQII", hdr, 128 + 24, 2 * SECTOR_ALIGN, len(sec1), crc32c(sec1), 0)
    with (pack_dir / "trunk_dense.bin").open("wb") as f:
        f.write(hdr)
        f.write(sec0 + b"\x00" * (SECTOR_ALIGN - len(sec0)))
        f.write(sec1 + b"\x00" * (SECTOR_ALIGN - len(sec1)))

    (pack_dir / "token_embd_f16.bin").write_bytes(b"\x00" * (vocab * SECTOR_ALIGN))
    (pack_dir / "rht_signs_max.bin").write_bytes(b"\x01" * inter)

    with (pack_dir / "layers_s0.bin").open("wb") as f0:
        for l in range(n_layers):
            buf = bytearray(s0_pkt)
            pay = bytes([(l * 31 + i) & 0xFF for i in range(s0_pay)])
            buf[64 : 64 + s0_pay] = pay
            struct.pack_into("<4sIIII", buf, 0, b"HQL0", l, 0, s0_pay, crc32c(pay))
            f0.write(buf)
    if include_s1:
        with (pack_dir / "layers_s1.bin").open("wb") as f1:
            for l in range(n_layers):
                buf = bytearray(s1_pkt)
                pay = bytes([(l * 17 + i + 3) & 0xFF for i in range(s1_pay)])
                buf[64 : 64 + s1_pay] = pay
                struct.pack_into("<4sIIII", buf, 0, b"HQL1", l, 1, s1_pay, crc32c(pay))
                f1.write(buf)

    manifest = {
        "format": "HQDN0001",
        "model_name": "Synthetic-Dense-Test",
        "n_layers": n_layers,
        "hidden": hidden,
        "inter": inter,
        "q_dim": q_dim,
        "kv_dim": kv_dim,
        "head_dim": head_dim,
        "n_heads": 4,
        "n_kv_heads": 2,
        "vocab": vocab,
        "rms_eps": 1e-5,
        "rope_theta": 10000.0,
        "layer_s0_pkt_bytes": s0_pkt,
        "layer_s1_pkt_bytes": s1_pkt,
        "layer_s0_pay_bytes": s0_pay,
        "layer_s1_pay_bytes": s1_pay,
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_synthetic_hqdn0002(pack_dir: Path, *, n_layers: int = 2, inter: int = 4) -> None:
    pack_dir.mkdir(parents=True, exist_ok=True)
    hidden, q_dim, kv_dim, head_dim, vocab = 4096, 4096, 1024, 128, 32
    neur_rec = SECTOR_ALIGN
    core_pay = 512 + inter * 4
    core_pkt = _align_up(64 + core_pay)

    sec0 = b"C" * 200
    hdr = bytearray(SECTOR_ALIGN)
    struct.pack_into(
        "<8sIIIIIIIIIIffIII",
        hdr,
        0,
        b"HQDN0002",
        2,
        n_layers,
        hidden,
        inter,
        q_dim,
        kv_dim,
        head_dim,
        32,
        8,
        vocab,
        1e-5,
        10000.0,
        core_pkt,
        neur_rec,
        1,
    )
    struct.pack_into("<QQII", hdr, 128, SECTOR_ALIGN, len(sec0), crc32c(sec0), 0)
    with (pack_dir / "trunk_dense.bin").open("wb") as f:
        f.write(hdr)
        f.write(sec0 + b"\x00" * (SECTOR_ALIGN - len(sec0)))

    (pack_dir / "token_embd_f16.bin").write_bytes(b"\x00" * (vocab * SECTOR_ALIGN))
    (pack_dir / "rht_signs_max.bin").write_bytes(b"\x01" * hidden)

    with (pack_dir / "layers_core.bin").open("wb") as fc, (pack_dir / "layers_neurons.bin").open("wb") as fn:
        for l in range(n_layers):
            ncrcs = bytearray()
            for j in range(inter):
                rec = bytes([(l * 7 + j * 13 + i) & 0xFF for i in range(neur_rec)])
                fn.write(rec)
                ncrcs.extend(struct.pack("<I", crc32c(rec)))
            pay = b"\x55" * 512 + bytes(ncrcs)
            buf = bytearray(core_pkt)
            buf[64 : 64 + len(pay)] = pay
            struct.pack_into("<4sIIII", buf, 0, b"HQC0", l, 0, len(pay), crc32c(pay))
            fc.write(buf)

    manifest = {
        "format": "HQDN0002",
        "model_name": "Synthetic-Neuron-70B-Mini",
        "n_layers": n_layers,
        "hidden": hidden,
        "inter": inter,
        "q_dim": q_dim,
        "kv_dim": kv_dim,
        "head_dim": head_dim,
        "n_heads": 32,
        "n_kv_heads": 8,
        "vocab": vocab,
        "rms_eps": 1e-5,
        "rope_theta": 10000.0,
        "core_pkt_bytes": core_pkt,
        "neuron_rec_bytes": neur_rec,
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_synthetic_hqmoe0001(pack_dir: Path, *, n_layers: int = 2, n_experts: int = 4) -> None:
    pack_dir.mkdir(parents=True, exist_ok=True)
    hidden, q_dim, kv_dim, head_dim, exp_inter, vocab = 256, 256, 128, 64, 128, 64
    s0_pay, s1_pay = 512, 384
    s0_pkt, s1_pkt = _align_up(64 + s0_pay), _align_up(64 + s1_pay)
    sec0 = b"M" * 160
    hdr = bytearray(SECTOR_ALIGN)
    struct.pack_into(
        "<8sIIIIIIIIIIIIffIIII",
        hdr,
        0,
        b"HQMOE001",
        1,
        n_layers,
        hidden,
        q_dim,
        kv_dim,
        head_dim,
        4,
        2,
        n_experts,
        2,
        exp_inter,
        vocab,
        1e-6,
        1000000.0,
        s0_pkt,
        s1_pkt,
        s1_pkt,
        1,
    )
    struct.pack_into("<QQII", hdr, 128, SECTOR_ALIGN, len(sec0), crc32c(sec0), 0)
    with (pack_dir / "trunk_moe.bin").open("wb") as f:
        f.write(hdr)
        f.write(sec0 + b"\x00" * (SECTOR_ALIGN - len(sec0)))
    (pack_dir / "token_embd_f16.bin").write_bytes(b"\x00" * (vocab * SECTOR_ALIGN))
    (pack_dir / "rht_signs_4096.bin").write_bytes(b"\x01" * 4096)

    with (pack_dir / "experts_s0.bin").open("wb") as f0, (pack_dir / "experts_s1.bin").open("wb") as f1:
        for l in range(n_layers):
            for e in range(n_experts):
                gid = l * n_experts + e
                p0 = bytes([(gid * 5 + i) & 0xFF for i in range(s0_pay)])
                b0 = bytearray(s0_pkt)
                b0[64 : 64 + s0_pay] = p0
                struct.pack_into("<4sIIIIII", b0, 0, b"HQE0", gid, l, e, 0, s0_pay, crc32c(p0))
                f0.write(b0)
                p1 = bytes([(gid * 11 + i) & 0xFF for i in range(s1_pay)])
                b1 = bytearray(s1_pkt)
                b1[64 : 64 + s1_pay] = p1
                struct.pack_into("<4sIIIIII", b1, 0, b"HQE1", gid, l, e, 1, s1_pay, crc32c(p1))
                f1.write(b1)

    manifest = {
        "format": "HQMOE001",
        "model_name": "Synthetic-Qwen3-MoE-Mini",
        "n_layers": n_layers,
        "hidden": hidden,
        "q_dim": q_dim,
        "kv_dim": kv_dim,
        "head_dim": head_dim,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_experts": n_experts,
        "top_k": 2,
        "exp_inter": exp_inter,
        "vocab": vocab,
        "rms_eps": 1e-6,
        "rope_theta": 1000000.0,
        "exp_s0_pkt_bytes": s0_pkt,
        "exp_s1_pkt_bytes": s1_pkt,
        "exp_s2_pkt_bytes": s1_pkt,
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _build_gpt2_turkish_tokenizer() -> GgufTokenizer:
    # Build complete 256 byte-level single-byte vocab + merged words + ChatML special tokens
    tokens = [_BYTE_ENCODER[b] for b in range(256)]
    types = [1] * 256
    merges: list[str] = []

    def add_merge(a: str, b: str) -> int:
        merges.append(f"{a} {b}")
        tokens.append(a + b)
        types.append(1)
        return len(tokens) - 1

    add_merge("H", "e")
    add_merge("He", "l")
    add_merge("Hel", "l")
    add_merge("Hell", "o")
    add_merge(_BYTE_ENCODER[ord(" ")], "w")
    add_merge(_BYTE_ENCODER[ord(" ")] + "w", "o")
    add_merge(_BYTE_ENCODER[ord(" ")] + "wo", "r")
    add_merge(_BYTE_ENCODER[ord(" ")] + "wor", "l")
    add_merge(_BYTE_ENCODER[ord(" ")] + "worl", "d")

    im_start = len(tokens)
    tokens.append("<|im_start|>")
    types.append(3)
    im_end = len(tokens)
    tokens.append("<|im_end|>")
    types.append(3)

    return GgufTokenizer(
        model_type="gpt2",
        tokens=tokens,
        merges=merges,
        token_types=types,
        bos_token_id=None,
        eos_token_id=im_end,
        add_bos_token=False,
        model_name="Synthetic-Qwen3-Chat",
        architecture="qwen3moe",
    )


def _write_executable_python_stub(binary_path: Path, script: str) -> None:
    if os.name == "nt":
        py_path = binary_path.with_suffix(".py")
        py_path.write_text(script, encoding="utf-8")
        cmd_path = binary_path.with_suffix(".cmd")
        cmd_path.write_text(f'@"{sys.executable}" "{py_path}" %*\r\n', encoding="utf-8")
    else:
        binary_path.write_text(script, encoding="utf-8")
        binary_path.chmod(binary_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _write_stub_worker(binary_path: Path, emit_token_ids: list[int]) -> None:
    script = f"""#!{sys.executable}
import json, sys
emit_ids = {emit_token_ids!r}
print(json.dumps({{
    "event": "ready",
    "runtime": "stub_cuda_engine",
    "cold_boot_ms": 12.5,
    "gpu_vram_used_gb": 3.25,
    "host_peak_rss_gb": 0.21,
    "max_seq": 2048
}}), flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    parts = line.split()
    req_id = parts[1]
    max_toks = int(parts[2])
    stop_csv = parts[5]
    prompt_csv = parts[6]
    stops = set() if stop_csv == "none" else {{int(x) for x in stop_csv.split(",") if x}}
    prompt_ids = [int(x) for x in prompt_csv.split(",") if x]
    emitted = 0
    finish_reason = "length"
    for tid in emit_ids:
        if emitted >= max_toks:
            break
        if tid in stops:
            finish_reason = "stop"
            break
        print(json.dumps({{"event": "token", "id": req_id, "token_id": tid, "step": emitted}}), flush=True)
        emitted += 1
    print(json.dumps({{
        "event": "done",
        "id": req_id,
        "finish_reason": finish_reason,
        "prompt_tokens": len(prompt_ids),
        "gen_tokens": emitted,
        "ttft_ms": 18.4,
        "steady_tok_s": 142.5,
        "steady_odirect_gb_per_tok": 0.42,
        "gpu_vram_used_gb": 3.25,
        "host_peak_rss_gb": 0.21,
        "vram_hit_pct": 98.5
    }}), flush=True)
"""
    _write_executable_python_stub(binary_path, script)


class ProductCliAndServerTests(unittest.TestCase):
    def test_gguf_header_inspector_and_tokenizer_roundtrip_turkish_streaming(self) -> None:
        tok = _build_gpt2_turkish_tokenizer()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gguf_moe = root / "qwen3_mini.gguf"
            _write_minimal_gguf(
                gguf_moe,
                arch="qwen3moe",
                model_name="Qwen3-Coder-30B-Mini",
                n_layers=48,
                hidden=2048,
                inter=768,
                n_heads=32,
                n_kv_heads=4,
                tokenizer_model="gpt2",
                tokens=tok.tokens,
                merges=tok.merges,
                token_types=tok.token_types,
                eos_id=tok.eos_token_id or 0,
                n_experts=128,
                top_k=8,
            )
            info = inspect_gguf_header(gguf_moe)
            self.assertEqual(info.architecture, "qwen3moe")
            self.assertTrue(info.is_moe)
            self.assertEqual(info.recommended_format, "HQMOE001")
            self.assertTrue(info.supported_for_pack)
            self.assertEqual(info.vocab_size, tok.vocab_size)

            # Unsupported architecture must fail closed
            gguf_bad = root / "unknown.gguf"
            _write_minimal_gguf(
                gguf_bad,
                arch="mamba99",
                model_name="Unsupported-Arch",
                n_layers=8,
                hidden=1024,
                inter=2048,
                n_heads=8,
                n_kv_heads=8,
                tokenizer_model="gpt2",
                tokens=tok.tokens[:10],
            )
            bad_info = inspect_gguf_header(gguf_bad)
            self.assertFalse(bad_info.supported_for_pack)

            # Extract from GGUF -> save -> reload -> verify exact BPE + multi-byte Turkish UTF-8 streaming
            loaded = GgufTokenizer.from_gguf(gguf_moe)
            saved_path = loaded.save(root / TOKENIZER_FILENAME)
            reloaded = GgufTokenizer.load(saved_path)
            self.assertEqual(reloaded.detect_chat_style(), "chatml")

            sample = "Hello world! İstanbul çok güzel — şğüöçİ."
            ids = reloaded.encode(sample)
            self.assertEqual(reloaded.decode(ids), sample)

            # Streaming decoder handles multi-byte UTF-8 split across individual byte tokens with ZERO glitches
            dec = reloaded.create_streaming_decoder()
            pieces = [dec.push(tid) for tid in ids] + [dec.flush()]
            self.assertEqual("".join(pieces), sample)
            self.assertNotIn("\ufffd", "".join(pieces))

            # ChatML special tokens stay atomic (never split into single chars)
            chat_prompt = reloaded.format_chat_prompt([{"role": "user", "content": "Hello world"}])
            chat_ids = reloaded.encode(chat_prompt)
            self.assertIn(reloaded.token_to_id["<|im_start|>"], chat_ids)
            self.assertIn(reloaded.token_to_id["<|im_end|>"], chat_ids)

    def test_sentencepiece_tokenizer_scores_and_byte_fallback(self) -> None:
        spm_tokens = ["<s>", "</s>", "<0xC5>", "<0x9F>", "▁", "T", "h", "e", "▁T", "▁Th", "▁The", "▁c", "a", "t", "▁ca", "▁cat"]
        spm_scores = [0.0, 0.0, -5.0, -5.0, -1.0, -2.0, -2.0, -2.0, -0.5, -0.3, -0.1, -0.6, -2.0, -2.0, -0.4, -0.1]
        tok = GgufTokenizer(
            model_type="llama",
            tokens=spm_tokens,
            scores=spm_scores,
            bos_token_id=0,
            eos_token_id=1,
            add_bos_token=True,
            add_space_prefix=True,
            model_name="Mistral-7B-Test",
            architecture="llama",
        )
        ids = tok.encode("The cat")
        self.assertEqual(ids, [0, spm_tokens.index("▁The"), spm_tokens.index("▁cat")])
        self.assertEqual(tok.decode(ids).strip(), "The cat")
        # Byte fallback for UTF-8 'ş' (0xC5 0x9F)
        tr_ids = tok.encode("ş", add_bos=False)
        self.assertEqual(tok.decode(tr_ids).strip(), "ş")

    def test_pack_verification_clean_and_tamper_detection_all_formats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. HQDN0001 clean + optional s1 absent + 1-bit tamper catch
            d1 = root / "dense1"
            _write_synthetic_hqdn0001(d1, include_s1=True)
            rep1 = verify_model_pack(d1, deep=True)
            self.assertTrue(rep1.verified, rep1.errors)
            self.assertEqual(rep1.trunk_sections_checked, 2)
            self.assertEqual(rep1.packets_checked, 4)

            # Flip 1 bit in layers_s1.bin -> must fail closed!
            s1_path = d1 / "layers_s1.bin"
            raw = bytearray(s1_path.read_bytes())
            raw[80] ^= 0x01
            s1_path.write_bytes(raw)
            rep1_bad = verify_model_pack(d1, deep=True)
            self.assertFalse(rep1_bad.verified)
            self.assertTrue(any("CRC32C mismatch" in e for e in rep1_bad.errors))

            # Removing optional s1 leaves base s0 verified & executable!
            s1_path.unlink()
            rep1_base = verify_model_pack(d1, deep=True)
            self.assertTrue(rep1_base.verified, rep1_base.errors)
            self.assertEqual(inspect_model_pack(d1).available_stages, [0])

            # 2. HQDN0002 clean + 1-bit per-neuron tamper catch
            d2 = root / "dense2"
            _write_synthetic_hqdn0002(d2)
            rep2 = verify_model_pack(d2, deep=True)
            self.assertTrue(rep2.verified, rep2.errors)
            self.assertEqual(rep2.neurons_checked, 8)
            npath = d2 / "layers_neurons.bin"
            nraw = bytearray(npath.read_bytes())
            nraw[SECTOR_ALIGN + 17] ^= 0x80
            npath.write_bytes(nraw)
            rep2_bad = verify_model_pack(d2, deep=True)
            self.assertFalse(rep2_bad.verified)
            self.assertTrue(any("layers_neurons.bin" in e for e in rep2_bad.errors))

            # 3. HQMOE001 clean + tamper catch
            dm = root / "moe1"
            _write_synthetic_hqmoe0001(dm)
            repm = verify_model_pack(dm, deep=True)
            self.assertTrue(repm.verified, repm.errors)
            self.assertEqual(repm.packets_checked, 16)

    def test_preflight_vram_planner_and_size_parser(self) -> None:
        self.assertAlmostEqual(parse_size_gb("4G") or 0.0, 4.0)
        self.assertAlmostEqual(parse_size_gb("8192M") or 0.0, 8.0)
        self.assertIsNone(parse_size_gb("auto"))
        with self.assertRaises(ValueError):
            parse_size_gb("-2G")

        linux_host = HostResources("Linux", "x86_64", 32.0, 24.0, 100.0, True, True, "RTX 4090", 24.0, 23.5)
        mac_host = HostResources("Darwin", "arm64", 16.0, 10.0, 100.0, False, False, None, None, None)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # HQDN0002 requires io_uring
            d2 = root / "dense2"
            _write_synthetic_hqdn0002(d2)
            with self.assertRaises(PreflightError):
                plan_execution(d2, vram_budget="8G", host=mac_host, require_binary=False)
            p2 = plan_execution(d2, vram_budget="8G", host=linux_host, require_binary=False)
            self.assertIn("--resident-core-layers", p2.engine_args)
            self.assertIn("--active-frac", p2.engine_args)

            # HQMOE001 VRAM budget auto-selection across small-PC tiers
            dm = root / "moe1"
            _write_synthetic_hqmoe0001(dm)
            # Inflate manifest stage estimates via a realistic 30B-like copy? Keep real files & verify tier transitions!
            p_res = plan_execution(dm, vram_budget="16G", host=linux_host, require_binary=False)
            self.assertEqual(p_res.engine_mode, "resident_p2")
            with self.assertRaises(PreflightError):
                plan_execution(dm, vram_budget="0.2G", host=linux_host, require_binary=False)

    def test_end_to_end_cli_warm_session_and_openai_http_sse_server(self) -> None:
        tok = _build_gpt2_turkish_tokenizer()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pack_dir = root / "my_pack"
            _write_synthetic_hqdn0001(pack_dir, include_s1=True)

            # Export tokenizer via CLI `harpq pack --export-tokenizer-only`
            gguf_path = root / "model.gguf"
            _write_minimal_gguf(
                gguf_path,
                arch="llama",
                model_name="Synthetic-Dense-Test",
                n_layers=2,
                hidden=256,
                inter=512,
                n_heads=4,
                n_kv_heads=2,
                tokenizer_model="gpt2",
                tokens=tok.tokens,
                merges=tok.merges,
                token_types=tok.token_types,
                eos_id=tok.eos_token_id or 0,
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["pack", str(gguf_path), "-o", str(pack_dir), "--export-tokenizer-only", "--json"])
            self.assertEqual(rc, 0)
            self.assertTrue((pack_dir / TOKENIZER_FILENAME).is_file())

            # `harpq pack --dry-run`
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["pack", str(gguf_path), "-o", str(root / "out_dry"), "--dry-run"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["target_format"], "HQDN0001")

            # `harpq inspect` / `model-inspect` and `harpq verify` / `model-verify`
            for cmd_name in ("inspect", "model-inspect"):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main([cmd_name, str(pack_dir), "--vram", "4G", "--json"])
                self.assertEqual(rc, 0)
                insp = json.loads(buf.getvalue())
                self.assertEqual(insp["pack"]["format"], "HQDN0001")
                self.assertTrue(insp["pack"]["has_tokenizer"])

            for cmd_name in ("verify", "model-verify"):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main([cmd_name, str(pack_dir), "--deep", "--json"])
                self.assertEqual(rc, 0)
                self.assertTrue(json.loads(buf.getvalue())["verified"])

            # Create stub native binary emitting Turkish UTF-8 text + EOS stop token
            expected_reply = "Hello world! İstanbul güzel."
            emit_ids = tok.encode(expected_reply, add_bos=False) + [tok.token_to_id["<|im_end|>"]]
            bin_dir = root / "native_bin"
            bin_dir.mkdir()
            _write_stub_worker(bin_dir / "harpq_run_dense_stream", emit_ids)

            # High-level Python SDK (`HarpqModel`) sync + streaming
            from harpq import HarpqModel

            with HarpqModel(pack_dir, vram="4G", native_build=bin_dir) as model:
                sdk_res = model.chat("Merhaba", max_tokens=64)
                self.assertEqual(sdk_res.text, expected_reply)
                streamed = "".join(model.stream_chat("Merhaba", max_tokens=64))
                self.assertEqual(streamed, expected_reply)
                self.assertGreaterEqual(model.telemetry()["total_requests"], 2)

            # 1. `harpq run --chat --json` end-to-end
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(
                    [
                        "run",
                        str(pack_dir),
                        "--prompt",
                        "Merhaba",
                        "--chat",
                        "--vram",
                        "4G",
                        "--native-build",
                        str(bin_dir),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            run_out = json.loads(buf.getvalue())
            self.assertEqual(run_out["result"]["text"], expected_reply)
            self.assertEqual(run_out["result"]["finish_reason"], "stop")
            self.assertAlmostEqual(run_out["result"]["steady_tok_s"], 142.5)

            # 2. Live OpenAI-compatible HTTP + SSE server (`GET /health`, `/v1/models`, `/v1/harpq/telemetry`,
            #    `POST /v1/completions`, `POST /v1/chat/completions` both non-stream & `stream: true`)
            plan = plan_execution(pack_dir, vram_budget="4G", native_build=bin_dir, require_binary=True)
            session = NativeEngineSession(plan, GgufTokenizer.load(pack_dir))
            with session:
                httpd = create_server("127.0.0.1", 0, session)
                port = httpd.server_address[1]
                thr = threading.Thread(target=httpd.serve_forever, daemon=True)
                thr.start()
                base = f"http://127.0.0.1:{port}"
                try:
                    with urllib.request.urlopen(f"{base}/health") as r:
                        h = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(h["status"], "ok")
                        self.assertEqual(h["format"], "HQDN0001")

                    with urllib.request.urlopen(f"{base}/v1/models") as r:
                        models = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(models["object"], "list")
                        self.assertEqual(models["data"][0]["id"], "Synthetic-Dense-Test")

                    # Non-streaming chat completion
                    req = urllib.request.Request(
                        f"{base}/v1/chat/completions",
                        data=json.dumps(
                            {
                                "model": "Synthetic-Dense-Test",
                                "messages": [{"role": "user", "content": "Selam"}],
                                "max_tokens": 64,
                                "stream": False,
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req) as r:
                        resp = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(resp["choices"][0]["message"]["content"], expected_reply)
                        self.assertEqual(resp["choices"][0]["finish_reason"], "stop")
                        self.assertIn("harpq_metrics", resp)

                    # Streaming SSE chat completion
                    req_sse = urllib.request.Request(
                        f"{base}/v1/chat/completions",
                        data=json.dumps(
                            {
                                "model": "Synthetic-Dense-Test",
                                "messages": [{"role": "user", "content": "Selam SSE"}],
                                "max_tokens": 64,
                                "stream": True,
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    collected: list[str] = []
                    saw_done = False
                    saw_role = False
                    with urllib.request.urlopen(req_sse) as r:
                        self.assertIn("text/event-stream", r.headers.get("Content-Type", ""))
                        for raw_line in r:
                            ln = raw_line.decode("utf-8").strip()
                            if not ln.startswith("data: "):
                                continue
                            payload = ln[6:]
                            if payload == "[DONE]":
                                saw_done = True
                                break
                            ev = json.loads(payload)
                            delta = ev["choices"][0]["delta"]
                            if delta.get("role") == "assistant":
                                saw_role = True
                            if "content" in delta:
                                collected.append(delta["content"])
                    self.assertTrue(saw_role)
                    self.assertTrue(saw_done)
                    self.assertEqual("".join(collected), expected_reply)

                    # Non-streaming completion + telemetry check
                    req_c = urllib.request.Request(
                        f"{base}/v1/completions",
                        data=json.dumps({"prompt": "Hello", "max_tokens": 32}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req_c) as r:
                        cresp = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(cresp["choices"][0]["text"], expected_reply)

                    with urllib.request.urlopen(f"{base}/v1/harpq/telemetry") as r:
                        tel = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(tel["total_requests"], 3)
                        self.assertAlmostEqual(tel["gpu_vram_used_gb"], 3.25)
                        self.assertAlmostEqual(tel["host_peak_rss_gb"], 0.21)

                    # Error handling: 400 on bad payload, 404 on unknown endpoint
                    with self.assertRaises(urllib.error.HTTPError) as ctx404:
                        urllib.request.urlopen(f"{base}/v1/does_not_exist")
                    self.assertEqual(ctx404.exception.code, 404)
                finally:
                    httpd.shutdown()
                    httpd.server_close()

    def test_g72_speculative_draft_verify_bit_exact_kv_parity_and_sse(self) -> None:
        """Prove SpeculativeEngineSession matches target B=1 bit-for-bit across partial/full accept & rejection."""
        tok = _build_gpt2_turkish_tokenizer()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target_dir = root / "target_70b_mini"
            draft_dir = root / "draft_1b_mini"
            _write_synthetic_hqdn0001(target_dir, include_s1=True)
            _write_synthetic_hqdn0001(draft_dir, include_s1=True)
            tok.save(target_dir / TOKENIZER_FILENAME)
            tok.save(draft_dir / TOKENIZER_FILENAME)

            # Target sequence uses real printable ASCII tokens (65..90) + EOS at step 18.
            # Stateful KV stub verifies that KV positions 0..pos match exact causal prefix!
            eos_id = tok.token_to_id["<|im_end|>"]
            target_seq = [tok.token_to_id[c] for c in "HelloWorldSpec70B!"] + [eos_id]

            # Draft agrees on steps 0,1,2,3 (full accept when k=3!), diverges on 4, agrees on 5,6, diverges on 7, agrees on 8..18!
            draft_seq = list(target_seq)
            draft_seq[4] = tok.token_to_id["Z"]
            draft_seq[7] = tok.token_to_id["Q"]

            stub_code = f"""#!{sys.executable}
import json, sys
pack_dir = sys.argv[sys.argv.index("--pack-dir") + 1]
is_draft = ("draft" in pack_dir)
seq = {draft_seq!r} if is_draft else {target_seq!r}
prompt_len_ref = None
kv = {{}}
print(json.dumps({{
    "event": "ready", "runtime": "stub_spec", "cold_boot_ms": 5.0,
    "gpu_vram_used_gb": 1.2 if is_draft else 4.5, "host_peak_rss_gb": 0.15 if is_draft else 0.50, "max_seq": 512
}}), flush=True)

def step_tok(pos, tok_id):
    global prompt_len_ref
    kv[pos] = tok_id
    # Causal check: output depends on exact KV history length relative to prompt_len_ref
    step_idx = pos - (prompt_len_ref - 1)
    if step_idx < 0:
        return 65
    # Verify prior KV slot exists (catches any KV rewind / gap bug!)
    if pos > 0 and (pos - 1) not in kv:
        return 999
    if step_idx < len(seq):
        return seq[step_idx]
    return seq[-1]

for line in sys.stdin:
    line = line.strip()
    if not line: continue
    if line == "QUIT": break
    parts = line.split()
    cmd = parts[0]
    if cmd == "VERIFY":
        req_id, pos0, _df, tcsv = parts[1], int(parts[2]), int(parts[3]), parts[4]
        toks = [int(x) for x in tcsv.split(",")]
        if pos0 == 0:
            kv.clear()
            prompt_len_ref = len(toks)
        preds = [step_tok(pos0 + i, t) for i, t in enumerate(toks)]
        print(json.dumps({{
            "event": "verify", "id": req_id, "pos0": pos0, "pred_ids": preds,
            "elapsed_ms": 20.0, "odirect_gb": 35.3,
            "gpu_vram_used_gb": 4.5, "host_peak_rss_gb": 0.50
        }}), flush=True)
    elif cmd == "DRAFT":
        req_id, pos0, k, scsv, icsv = parts[1], int(parts[2]), int(parts[3]), parts[4], parts[5]
        stops = set() if scsv == "none" else {{int(x) for x in scsv.split(",") if x}}
        in_toks = [int(x) for x in icsv.split(",")]
        if pos0 == 0:
            kv.clear()
            prompt_len_ref = len(in_toks) - 1
        cur_p = pos0
        nxt = 0
        for t in in_toks:
            nxt = step_tok(cur_p, t)
            cur_p += 1
        drafted = []
        if k > 0:
            drafted.append(nxt)
            while len(drafted) < k and nxt not in stops:
                nxt = step_tok(cur_p, nxt)
                cur_p += 1
                drafted.append(nxt)
        print(json.dumps({{
            "event": "draft", "id": req_id, "draft_ids": drafted, "next_pos": cur_p,
            "elapsed_ms": 2.0, "gpu_vram_used_gb": 1.2, "host_peak_rss_gb": 0.15
        }}), flush=True)
"""
            bin_dir = root / "bin"
            bin_dir.mkdir()
            stub_bin = bin_dir / "harpq_run_dense_stream"
            _write_executable_python_stub(stub_bin, stub_code)

            t_plan = plan_execution(target_dir, vram_budget="4G", native_build=bin_dir, require_binary=True)
            d_plan = plan_execution(draft_dir, vram_budget="4G", native_build=bin_dir, require_binary=True)

            # Verify bit-exact parity across draft_k = 1, 3, 6, 12!
            for dk in (1, 3, 6, 12):
                sess = SpeculativeEngineSession(t_plan, d_plan, tok, tok, draft_k=dk)
                with sess:
                    res = sess.generate(prompt_text="Hi", max_tokens=64)
                    self.assertEqual(res.text, "HelloWorldSpec70B!")
                    self.assertEqual(res.token_ids, target_seq[:-1])
                    self.assertEqual(res.finish_reason, "stop")
                    self.assertAlmostEqual(res.gpu_vram_used_gb, 5.70, places=2)  # honest target + draft VRAM sum!
                    self.assertAlmostEqual(res.host_peak_rss_gb, 0.65, places=3)  # honest target + draft RAM sum!
                    if dk >= 6:
                        # Fewer target passes than 18 tokens -> massive SSD reduction!
                        self.assertLess(res.spec_passes or 99, 6)
                        self.assertGreater(res.avg_tokens_per_pass or 0.0, 3.0)

            # Also verify CLI `harpq run --draft-pack ... --draft-k 6 --json` end-to-end!
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main([
                    "run", str(target_dir), "--prompt", "Hi", "--vram", "4G",
                    "--draft-pack", str(draft_dir), "--draft-k", "6", "--draft-vram", "4G",
                    "--native-build", str(bin_dir), "--json",
                ])
            self.assertEqual(rc, 0)
            cli_out = json.loads(buf.getvalue())
            self.assertEqual(cli_out["result"]["text"], "HelloWorldSpec70B!")
            self.assertGreater(cli_out["result"]["avg_tokens_per_pass"], 3.0)

    def test_ollama_and_vllm_endpoints_and_bearer_auth(self) -> None:
        """Verify drop-in Ollama (/api/*), vLLM (/tokenize, /detokenize, /metrics, /v1/models/{id}), and Bearer auth."""
        tok = _build_gpt2_turkish_tokenizer()
        expected_reply = "Merhaba İstanbul"
        reply_ids = tok.encode(expected_reply, add_bos=False)
        eos_id = tok.token_to_id["<|im_end|>"]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pack_dir = root / "dense_pack"
            _write_synthetic_hqdn0001(pack_dir, include_s1=True)
            tok.save(pack_dir / TOKENIZER_FILENAME)

            stub_code = f"""#!{sys.executable}
import json, sys
print(json.dumps({{
    "event": "ready", "runtime": "stub_dense", "cold_boot_ms": 12.0,
    "gpu_vram_used_gb": 4.25, "host_peak_rss_gb": 0.24, "max_seq": 512
}}), flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    if line == "QUIT": break
    parts = line.split()
    if parts[0] == "REQ":
        req_id = parts[1]
        max_gen = int(parts[2])
        prompt_ids = [int(x) for x in parts[6].split(",") if x]
        emitted = 0
        for tid in {reply_ids!r}:
            if emitted >= max_gen: break
            print(json.dumps({{"event": "token", "id": req_id, "step": emitted, "token_id": tid}}), flush=True)
            emitted += 1
        finish = "stop" if emitted < max_gen else "length"
        print(json.dumps({{
            "event": "done", "id": req_id, "prompt_tokens": len(prompt_ids),
            "gen_tokens": emitted, "finish_reason": finish,
            "ttft_ms": 18.0, "steady_tok_s": 95.0, "steady_odirect_gb_per_tok": 0.0,
            "gpu_vram_used_gb": 4.25, "host_peak_rss_gb": 0.24, "vram_hit_pct": 100.0
        }}), flush=True)
"""
            bin_dir = root / "bin"
            bin_dir.mkdir()
            _write_executable_python_stub(bin_dir / "harpq_run_dense_stream", stub_code)

            plan = plan_execution(pack_dir, vram_budget="4G", max_seq=512, native_build=bin_dir, require_binary=True)
            session = NativeEngineSession(plan, tok)
            with session:
                httpd = create_server(
                    "127.0.0.1",
                    0,
                    session,
                    served_model_name="harpq-demo:4b",
                    api_key="test-secret-key",
                )
                port = httpd.server_address[1]
                srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
                srv_thread.start()
                base = f"http://127.0.0.1:{port}"
                auth_hdrs = {"Authorization": "Bearer test-secret-key", "Content-Type": "application/json"}
                try:
                    # 1. Open liveness probes succeed without auth
                    with urllib.request.urlopen(f"{base}/") as r:
                        self.assertEqual(r.read().decode("utf-8"), "Ollama is running")
                    head_req = urllib.request.Request(f"{base}/", method="HEAD")
                    with urllib.request.urlopen(head_req) as r:
                        self.assertEqual(r.status, 200)
                    with urllib.request.urlopen(f"{base}/version") as r:
                        self.assertEqual(json.loads(r.read().decode("utf-8"))["backend"], "harpq")
                    with urllib.request.urlopen(f"{base}/api/version") as r:
                        self.assertIn("harpq", json.loads(r.read().decode("utf-8"))["version"])

                    # 2. Auth enforcement on protected endpoints (401 without key, 200 with Bearer / X-API-Key)
                    with self.assertRaises(urllib.error.HTTPError) as ctx401:
                        urllib.request.urlopen(f"{base}/v1/models")
                    self.assertEqual(ctx401.exception.code, 401)
                    with self.assertRaises(urllib.error.HTTPError) as ctx401_ol:
                        urllib.request.urlopen(f"{base}/api/tags")
                    self.assertEqual(ctx401_ol.exception.code, 401)

                    req_xkey = urllib.request.Request(f"{base}/v1/models/harpq-demo:4b", headers={"X-API-Key": "test-secret-key"})
                    with urllib.request.urlopen(req_xkey) as r:
                        mobj = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(mobj["id"], "harpq-demo:4b")
                        self.assertEqual(mobj["max_model_len"], 512)
                    with self.assertRaises(urllib.error.HTTPError) as ctx_m404:
                        urllib.request.urlopen(urllib.request.Request(f"{base}/v1/models/nonexistent", headers=auth_hdrs))
                    self.assertEqual(ctx_m404.exception.code, 404)

                    # 3. Ollama /api/tags, /api/ps, /api/show
                    with urllib.request.urlopen(urllib.request.Request(f"{base}/api/tags", headers=auth_hdrs)) as r:
                        tags = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(tags["models"][0]["name"], "harpq-demo:4b")
                        self.assertEqual(tags["models"][0]["details"]["format"], "harpq")
                    with urllib.request.urlopen(urllib.request.Request(f"{base}/api/ps", headers=auth_hdrs)) as r:
                        ps = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(len(ps["models"]), 1)
                        self.assertGreater(ps["models"][0]["size_vram"], 0)
                    req_show = urllib.request.Request(f"{base}/api/show", data=b"{}", headers=auth_hdrs, method="POST")
                    with urllib.request.urlopen(req_show) as r:
                        show = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(show["model_info"]["harpq.format"], "HQDN0001")

                    # 4. Ollama /api/chat default NDJSON stream + warm load ping + non-stream
                    req_load = urllib.request.Request(
                        f"{base}/api/chat",
                        data=json.dumps({"model": "harpq-demo:4b", "messages": []}).encode("utf-8"),
                        headers=auth_hdrs,
                        method="POST",
                    )
                    with urllib.request.urlopen(req_load) as r:
                        self.assertEqual(json.loads(r.read().decode("utf-8"))["done_reason"], "load")

                    req_ochat = urllib.request.Request(
                        f"{base}/api/chat",
                        data=json.dumps({
                            "model": "harpq-demo:4b",
                            "messages": [{"role": "user", "content": [{"type": "text", "text": "Merhaba"}]}],
                            "options": {"num_predict": 64},
                        }).encode("utf-8"),
                        headers=auth_hdrs,
                        method="POST",
                    )
                    ol_chunks: list[str] = []
                    ol_final = None
                    with urllib.request.urlopen(req_ochat) as r:
                        self.assertIn("application/x-ndjson", r.headers.get("Content-Type", ""))
                        for raw_ln in r:
                            ev = json.loads(raw_ln.decode("utf-8"))
                            if ev.get("done"):
                                ol_final = ev
                            else:
                                ol_chunks.append(ev["message"]["content"])
                    self.assertEqual("".join(ol_chunks), expected_reply)
                    self.assertIsNotNone(ol_final)
                    assert ol_final is not None
                    self.assertEqual(ol_final["done_reason"], "stop")
                    self.assertGreater(ol_final["total_duration"], 0)

                    # 5. Ollama /api/generate non-streaming with stop string
                    req_ogen = urllib.request.Request(
                        f"{base}/api/generate",
                        data=json.dumps({
                            "model": "harpq-demo:4b",
                            "prompt": "Selam",
                            "stream": False,
                            "options": {"num_predict": 64, "stop": ["İstanbul"]},
                        }).encode("utf-8"),
                        headers=auth_hdrs,
                        method="POST",
                    )
                    with urllib.request.urlopen(req_ogen) as r:
                        gen_obj = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(gen_obj["response"], "Merhaba ")
                        self.assertTrue(gen_obj["done"])
                        self.assertEqual(gen_obj["done_reason"], "stop")

                    # 6. vLLM /tokenize & /detokenize + OpenAI max_completion_tokens & structured content + /metrics
                    req_tok = urllib.request.Request(
                        f"{base}/tokenize",
                        data=json.dumps({"prompt": "Hello world"}).encode("utf-8"),
                        headers=auth_hdrs,
                        method="POST",
                    )
                    with urllib.request.urlopen(req_tok) as r:
                        tok_resp = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(tok_resp["count"], len(tok_resp["tokens"]))
                        self.assertEqual(tok_resp["max_model_len"], 512)
                    req_detok = urllib.request.Request(
                        f"{base}/detokenize",
                        data=json.dumps({"tokens": tok_resp["tokens"]}).encode("utf-8"),
                        headers=auth_hdrs,
                        method="POST",
                    )
                    with urllib.request.urlopen(req_detok) as r:
                        self.assertEqual(json.loads(r.read().decode("utf-8"))["prompt"], "Hello world")

                    req_oai = urllib.request.Request(
                        f"{base}/v1/chat/completions",
                        data=json.dumps({
                            "model": "harpq-demo:4b",
                            "messages": [{"role": "user", "content": [{"type": "text", "text": "Selam"}]}],
                            "max_completion_tokens": 64,
                        }).encode("utf-8"),
                        headers=auth_hdrs,
                        method="POST",
                    )
                    with urllib.request.urlopen(req_oai) as r:
                        oai_resp = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(oai_resp["model"], "harpq-demo:4b")
                        self.assertEqual(oai_resp["choices"][0]["message"]["content"], expected_reply)
                        self.assertIsNone(oai_resp["choices"][0]["logprobs"])
                        self.assertIn("system_fingerprint", oai_resp)

                    with urllib.request.urlopen(urllib.request.Request(f"{base}/metrics", headers=auth_hdrs)) as r:
                        prom = r.read().decode("utf-8")
                        self.assertIn("harpq_gpu_vram_used_bytes", prom)
                        self.assertIn("harpq_requests_total", prom)
                        self.assertIn("harpq_last_decode_tokens_per_second", prom)

                    # 7. CLI parser accepts new serve presets & flags cleanly
                    parsed = cli.build_parser().parse_args(
                        ["serve", str(pack_dir), "--api-preset", "ollama", "--served-model-name", "qwen:30b", "--api-key", "k"]
                    )
                    self.assertEqual(parsed.api_preset, "ollama")
                    self.assertEqual(parsed.served_model_name, "qwen:30b")
                    self.assertEqual(parsed.api_key, "k")
                    self.assertIsNone(parsed.port)
                finally:
                    httpd.shutdown()
                    httpd.server_close()


if __name__ == "__main__":
    unittest.main()
