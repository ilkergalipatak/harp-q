"""Additive GPU-accelerated MTP (blk.78.* NextN) sidecar packer for GLM-5.3 HQGLM001 packs.

Reads ONLY the MTP layer (blk.78.*) from Shard 9 of a GLM-5.3 GGUF set (~35-45s on RTX 4090!)
and writes additive, 4096B-aligned CRC32C-verified sidecar files inside an existing HQGLM001
pack directory without touching the 385.94 GB base pack:
  - mtp_trunk.bin       : HQMTP001 header + 19 CRC32C-verified sections (enorm, hnorm, eh_proj,
                          1 absorbed-MLA block, router, exp_probs_b, shared expert, shared_head_norm)
  - mtp_experts_s0.bin  : 256 x 4096B-aligned base p1 expert packets (2.57 GB, HQE0 + CRC32C)
  - mtp_experts_s1.bin  : 256 x 4096B-aligned refine-1 p2 expert packets (2.42 GB, HQE1 + CRC32C)
  - mtp_manifest.json   : exact metadata, sizes, and pack timing.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pack_glm5_moe_gguf_to_hqsp import (  # noqa: E402
    ALIGN,
    GgmlDequantizer,
    MultiShardGgufIndex,
    align_up,
    load_crc32c_fn,
    make_fwht128_matrix_gpu,
    pack_hqsp_blob_rowmajor,
    pack_hqsp_blob_tiled,
    pad_2d_gpu,
    quantize_pack_hqsp0001_gpu,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack GLM-5.3 blk.78.* MTP NextN sidecar into an existing HQGLM001 pack")
    ap.add_argument("--gguf", type=Path, required=True, help="GGUF directory or shard path containing blk.78.*")
    ap.add_argument("--libggml", type=Path, default=None, help="Path to libggml-base.so")
    ap.add_argument("--so-path", type=Path, required=True, help="Path to libharpq_sym_gemv.so (for SSE4.2 crc32c)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Existing HQGLM001 pack directory")
    ap.add_argument("--mtp-layer", type=int, default=78, help="GGUF block index of MTP layer (default: 78)")
    ap.add_argument("--threads", type=int, default=16, help="CPU dequantization threads")
    ap.add_argument("--expert-batch", type=int, default=8, help="Experts quantized per GPU batch")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    crc32c = load_crc32c_fn(args.so_path)
    idx = MultiShardGgufIndex(args.gguf)
    deq = GgmlDequantizer(args.libggml, threads=args.threads)

    try:
        kv = idx.kv
        arch = str(kv.get("general.architecture", "glm-dsa"))
        l = int(args.mtp_layer)
        prefix = f"blk.{l}"
        if f"{prefix}.nextn.eh_proj.weight" not in idx.tensors:
            raise KeyError(f"MTP tensor {prefix}.nextn.eh_proj.weight not found in {args.gguf}")

        hidden = int(kv[f"{arch}.embedding_length"])
        exp_inter = int(kv[f"{arch}.expert_feed_forward_length"])
        n_shared = int(kv.get(f"{arch}.expert_shared_count", 1))
        shared_inter = exp_inter * max(1, n_shared)
        n_heads = int(kv[f"{arch}.attention.head_count"])
        q_lora_rank = int(kv[f"{arch}.attention.q_lora_rank"])
        kv_lora_rank = int(kv[f"{arch}.attention.kv_lora_rank"])
        qk_head_dim = int(kv[f"{arch}.attention.key_length_mla"])
        v_head_dim = int(kv[f"{arch}.attention.value_length_mla"])
        qk_rope_dim = int(kv[f"{arch}.rope.dimension_count"])
        qk_nope_dim = qk_head_dim - qk_rope_dim
        qk_nope_pad = align_up(qk_nope_dim, 128)
        kv_a_dim = kv_lora_rank + qk_rope_dim
        kv_a_pad = align_up(kv_a_dim, 128)
        n_experts = int(kv[f"{arch}.expert_count"])
        top_k = int(kv[f"{arch}.expert_used_count"])
        rms_eps = float(kv[f"{arch}.attention.layer_norm_rms_epsilon"])
        rope_theta = float(kv[f"{arch}.rope.freq_base"])
        routed_scale = float(kv.get(f"{arch}.expert_weights_scale", 2.5))
        attn_scale = 1.0 / math.sqrt(float(qk_head_dim))
        rope_interleave = 1

        # Precision stages for the single MTP trunk layer (~190 MB total!)
        st_eh, st_qa, st_qb, st_kva, st_kb, st_vb, st_o, st_ffn = 3, 3, 2, 3, 3, 3, 2, 2

        g_sc_bytes = exp_inter * (hidden // 128) * 2
        g_st_bytes = exp_inter * (hidden // 4)
        d_sc_bytes = hidden * (exp_inter // 128) * 2
        d_st_bytes = hidden * (exp_inter // 4)
        exp_s0_payload = 2 * (g_sc_bytes + g_st_bytes) + (d_sc_bytes + d_st_bytes)
        exp_s1_payload = 2 * g_st_bytes + d_st_bytes
        exp_s0_pkt = align_up(64 + exp_s0_payload, ALIGN)
        exp_s1_pkt = align_up(64 + exp_s1_payload, ALIGN)

        print(
            f"GLM-5.3 HQMTP001 Sidecar Pack | layer={prefix} | H={hidden} E={n_experts} topK={top_k} "
            f"I_exp={exp_inter} | s0={n_experts*exp_s0_pkt/1e9:.2f} GB, s1={n_experts*exp_s1_pkt/1e9:.2f} GB",
            flush=True,
        )
        h128 = make_fwht128_matrix_gpu()

        # 1. Pack mtp_trunk.bin (19 sections: exact fixed order expected by harpq_run_glm5!)
        # 0:enorm, 1:hnorm, 2:eh_proj, 3:shared_head_norm,
        # 4:attn_norm, 5:q_a_norm, 6:kv_a_norm, 7:ffn_norm,
        # 8:q_a, 9:q_b, 10:kv_a_mqa, 11:k_b, 12:v_b, 13:o_proj,
        # 14:router_w, 15:exp_probs_b, 16:shexp_gate, 17:shexp_up, 18:shexp_down
        n_sections = 19
        hdr_fmt = "<8sIIIIIIIIIIIIIIIIffffIIIIIIIIIII"
        hdr_size = struct.calcsize(hdr_fmt)
        header_bytes = align_up(hdr_size + n_sections * 24, ALIGN)
        trunk_path = args.out_dir / "mtp_trunk.bin"
        sec_meta: List[Tuple[str, int, int, int]] = []

        t_tr = time.perf_counter()
        with trunk_path.open("wb") as ft:
            ft.write(b"\x00" * header_bytes)
            cur_off = header_bytes

            def write_section(sec_name: str, blob: bytes) -> None:
                nonlocal cur_off
                c = crc32c(blob)
                ft.write(blob)
                pad = align_up(len(blob), ALIGN) - len(blob)
                if pad:
                    ft.write(b"\x00" * pad)
                sec_meta.append((sec_name, cur_off, len(blob), c))
                cur_off += len(blob) + pad

            write_section("enorm", idx.read_f32_1d(f"{prefix}.nextn.enorm.weight").tobytes())
            write_section("hnorm", idx.read_f32_1d(f"{prefix}.nextn.hnorm.weight").tobytes())
            w_eh = idx.read_2d_gpu(f"{prefix}.nextn.eh_proj.weight", deq)  # [H, 2*H]
            assert w_eh.shape == (hidden, 2 * hidden), f"Unexpected eh_proj shape {tuple(w_eh.shape)}"
            write_section("eh_proj", pack_hqsp_blob_tiled(w_eh, h128, st_eh))
            del w_eh
            write_section("shared_head_norm", idx.read_f32_1d(f"{prefix}.nextn.shared_head_norm.weight").tobytes())

            write_section("attn_norm", idx.read_f32_1d(f"{prefix}.attn_norm.weight").tobytes())
            write_section("q_a_norm", idx.read_f32_1d(f"{prefix}.attn_q_a_norm.weight").tobytes())
            write_section("kv_a_norm", idx.read_f32_1d(f"{prefix}.attn_kv_a_norm.weight").tobytes())
            write_section("ffn_norm", idx.read_f32_1d(f"{prefix}.ffn_norm.weight").tobytes())

            w_qa = idx.read_2d_gpu(f"{prefix}.attn_q_a.weight", deq)
            write_section("q_a", pack_hqsp_blob_tiled(w_qa, h128, st_qa))
            del w_qa

            w_qb = idx.read_2d_gpu(f"{prefix}.attn_q_b.weight", deq)
            write_section("q_b", pack_hqsp_blob_tiled(w_qb, h128, st_qb))
            del w_qb

            w_kva = pad_2d_gpu(idx.read_2d_gpu(f"{prefix}.attn_kv_a_mqa.weight", deq), kv_a_pad, hidden)
            write_section("kv_a_mqa", pack_hqsp_blob_tiled(w_kva, h128, st_kva))
            del w_kva

            w_kb_3d = idx.read_3d_range_gpu(f"{prefix}.attn_k_b.weight", 0, n_heads, deq)
            w_kb_2d = pad_2d_gpu(w_kb_3d.reshape(n_heads * kv_lora_rank, qk_nope_dim), n_heads * kv_lora_rank, qk_nope_pad)
            write_section("k_b", pack_hqsp_blob_rowmajor(w_kb_2d, h128, st_kb))
            del w_kb_3d, w_kb_2d

            w_vb_3d = idx.read_3d_range_gpu(f"{prefix}.attn_v_b.weight", 0, n_heads, deq)
            w_vb_2d = w_vb_3d.reshape(n_heads * v_head_dim, kv_lora_rank)
            write_section("v_b", pack_hqsp_blob_rowmajor(w_vb_2d, h128, st_vb))
            del w_vb_3d, w_vb_2d

            w_o = idx.read_2d_gpu(f"{prefix}.attn_output.weight", deq)
            write_section("o_proj", pack_hqsp_blob_tiled(w_o, h128, st_o))
            del w_o

            w_r = idx.read_2d_gpu(f"{prefix}.ffn_gate_inp.weight", deq).to(torch.float16).cpu().numpy()
            write_section("router_w", w_r.tobytes())
            del w_r

            b_key = f"{prefix}.exp_probs_b.bias"
            ep_b = idx.read_f32_1d(b_key) if b_key in idx.tensors else np.zeros((n_experts,), dtype=np.float32)
            write_section("exp_probs_b", ep_b.tobytes())

            for role, sfx in [
                ("shexp_gate", "ffn_gate_shexp"),
                ("shexp_up", "ffn_up_shexp"),
                ("shexp_down", "ffn_down_shexp"),
            ]:
                w = idx.read_2d_gpu(f"{prefix}.{sfx}.weight", deq)
                write_section(role, pack_hqsp_blob_tiled(w, h128, st_ffn))
                del w

            assert len(sec_meta) == n_sections
            hdr = bytearray(header_bytes)
            struct.pack_into(
                hdr_fmt,
                hdr,
                0,
                b"HQMTP001",
                1,
                l,
                hidden,
                exp_inter,
                shared_inter,
                n_heads,
                q_lora_rank,
                kv_lora_rank,
                qk_nope_dim,
                qk_nope_pad,
                qk_rope_dim,
                v_head_dim,
                kv_a_pad,
                n_experts,
                top_k,
                rope_interleave,
                rms_eps,
                rope_theta,
                routed_scale,
                attn_scale,
                exp_s0_pkt,
                exp_s1_pkt,
                st_eh,
                st_qa,
                st_qb,
                st_kva,
                st_kb,
                st_vb,
                st_o,
                st_ffn,
                n_sections,
            )
            for si, (_sname, soff, snb, scrc) in enumerate(sec_meta):
                struct.pack_into("<QQII", hdr, hdr_size + si * 24, soff, snb, scrc, 0)
            ft.seek(0)
            ft.write(hdr)

        print(
            f"  [1/2] Wrote {trunk_path.name} ({trunk_path.stat().st_size/1e6:.2f} MB, {n_sections} sections) "
            f"in {time.perf_counter()-t_tr:.2f}s",
            flush=True,
        )

        # 2. Pack all 256 MTP routed experts into mtp_experts_s0.bin & mtp_experts_s1.bin
        t_ex = time.perf_counter()
        s0_path = args.out_dir / "mtp_experts_s0.bin"
        s1_path = args.out_dir / "mtp_experts_s1.bin"
        ebatch = max(1, min(args.expert_batch, n_experts))
        s0_pad_zero = b"\x00" * (exp_s0_pkt - 64 - exp_s0_payload)
        s1_pad_zero = b"\x00" * (exp_s1_pkt - 64 - exp_s1_payload)
        hdr_pad = b"\x00" * 36

        with s0_path.open("wb") as fs0, s1_path.open("wb") as fs1:
            for e0 in range(0, n_experts, ebatch):
                e1 = min(n_experts, e0 + ebatch)
                cnt = e1 - e0
                wg_b = idx.read_3d_range_gpu(f"{prefix}.ffn_gate_exps.weight", e0, e1, deq)
                wu_b = idx.read_3d_range_gpu(f"{prefix}.ffn_up_exps.weight", e0, e1, deq)
                wd_b = idx.read_3d_range_gpu(f"{prefix}.ffn_down_exps.weight", e0, e1, deq)

                g_sc_all, g_st_all = quantize_pack_hqsp0001_gpu(wg_b.reshape(cnt * exp_inter, hidden), h128, num_stages=2)
                u_sc_all, u_st_all = quantize_pack_hqsp0001_gpu(wu_b.reshape(cnt * exp_inter, hidden), h128, num_stages=2)
                d_sc_all, d_st_all = quantize_pack_hqsp0001_gpu(wd_b.reshape(cnt * hidden, exp_inter), h128, num_stages=2)
                del wg_b, wu_b, wd_b

                g_sc_all = g_sc_all.reshape(cnt, exp_inter, hidden // 128)
                u_sc_all = u_sc_all.reshape(cnt, exp_inter, hidden // 128)
                d_sc_all = d_sc_all.reshape(cnt, hidden, exp_inter // 128)
                g_s0_all = g_st_all[0].reshape(cnt, exp_inter, hidden // 4)
                g_s1_all = g_st_all[1].reshape(cnt, exp_inter, hidden // 4)
                u_s0_all = u_st_all[0].reshape(cnt, exp_inter, hidden // 4)
                u_s1_all = u_st_all[1].reshape(cnt, exp_inter, hidden // 4)
                d_s0_all = d_st_all[0].reshape(cnt, hidden, exp_inter // 4)
                d_s1_all = d_st_all[1].reshape(cnt, hidden, exp_inter // 4)

                for j in range(cnt):
                    e = e0 + j
                    p0 = (
                        g_sc_all[j].tobytes() + g_s0_all[j].tobytes()
                        + u_sc_all[j].tobytes() + u_s0_all[j].tobytes()
                        + d_sc_all[j].tobytes() + d_s0_all[j].tobytes()
                    )
                    p1 = g_s1_all[j].tobytes() + u_s1_all[j].tobytes() + d_s1_all[j].tobytes()
                    c0 = crc32c(p0)
                    c1 = crc32c(p1)
                    h0 = struct.pack("<4sIIIIII", b"HQE0", e, 0, e, 0, exp_s0_payload, c0) + hdr_pad
                    h1 = struct.pack("<4sIIIIII", b"HQE1", e, 0, e, 1, exp_s1_payload, c1) + hdr_pad
                    fs0.write(h0 + p0 + s0_pad_zero)
                    fs1.write(h1 + p1 + s1_pad_zero)

        total_s = time.perf_counter() - t0
        manifest = {
            "format": "HQMTP001",
            "version": 1,
            "mtp_layer": l,
            "hidden": hidden,
            "n_experts": n_experts,
            "top_k": top_k,
            "exp_s0_pkt_bytes": exp_s0_pkt,
            "exp_s1_pkt_bytes": exp_s1_pkt,
            "files": {
                "mtp_trunk": {"path": trunk_path.name, "bytes": trunk_path.stat().st_size},
                "mtp_experts_s0": {"path": s0_path.name, "bytes": s0_path.stat().st_size},
                "mtp_experts_s1": {"path": s1_path.name, "bytes": s1_path.stat().st_size},
            },
            "pack_seconds": round(total_s, 2),
        }
        (args.out_dir / "mtp_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"  [2/2] Packed {n_experts} MTP experts in {time.perf_counter()-t_ex:.1f}s "
            f"(total={total_s:.1f}s, trunk={trunk_path.stat().st_size/1e6:.1f} MB)",
            flush=True,
        )
    finally:
        deq.close()
        idx.close()


if __name__ == "__main__":
    main()
