"""Export shared FP16 model tensors (embed_tokens, norms, RHT signs, and p3 lm_head) for pure C++17/CUDA harpq_run.

Format HQSH0001 (4096-byte aligned, hardware SSE4.2 CRC32C verified):
  - Bytes [0..64): fixed binary header
  - Bytes [64..4096): zero padding
  - Bytes [4096..4096+payload_bytes): contiguous raw payload verified by payload_crc32c:
      1. embed_tokens      : float16 [vocab_size, hidden_size]
      2. in_norm_w         : float16 [num_layers, hidden_size]
      3. post_norm_w       : float16 [num_layers, hidden_size]
      4. final_norm_w      : float16 [hidden_size]
      5. signs_hidden      : int8    [hidden_size]
      6. signs_inter       : int8    [intermediate_size]
      7. lm_head_p3_codes0 : uint8   [vocab_size, hidden_size // 4]
      8. lm_head_p3_codes1 : uint8   [vocab_size, hidden_size // 4]
      9. lm_head_p3_codes2 : uint8   [vocab_size, hidden_size // 4]
     10. lm_head_p3_scales : uint16  [vocab_size * (hidden_size // 128)]  (tile-ordered [tr, tc, r_in_t])
  - Trailing zero padding to a 4096-byte boundary for O_DIRECT reading in C++!
"""
from __future__ import annotations

import argparse
from pathlib import Path
import struct

import numpy as np
import torch as t

from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
from harpq.symmetric_pack import _fast_crc32c, register_native_crc32c_lib
from run_g50_mistral_live_cuda import pack_sym_nest_rht_gpu
from score_down_swap_probe import GgufBank
from score_mistral_anchor import anchor_skeleton

HQSH_MAGIC = b"HQSH0001"
HQSH_HDR = struct.Struct("<8sIIIIIIIIffIQI")
assert HQSH_HDR.size == 64


def align_up(n: int, a: int = 4096) -> int:
    r = n % a
    return n if r == 0 else n + (a - r)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--so-path", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    a = p.parse_args()

    assert register_native_crc32c_lib(a.so_path)
    device = t.device("cuda:0")
    bank = GgufBank(a.gguf, a.lib, device)

    class Dummy:
        def linear(self, n, x, _p=None):
            raise NotImplementedError

    net, _st, _order, shared, cfg = anchor_skeleton(
        {n: {"shape": list(v[1])} for n, v in bank.spec.items() if not n.endswith(".weight")},
        Dummy(),
    )
    for n in sorted(shared):
        pp, k = n.rsplit(".", 1)
        setattr(net.get_submodule(pp), k, t.nn.Parameter(bank.tensor(n), requires_grad=False))

    vocab = int(cfg.vocab_size)
    hidden = int(cfg.hidden_size)
    inter = int(cfg.intermediate_size)
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    head_dim = hidden // n_heads
    eps = float(cfg.rms_norm_eps)
    rope_theta = float(getattr(cfg, "rope_theta", 10000.0))

    embed_f16 = net.model.embed_tokens.weight.detach().to(t.float16).cpu().contiguous().numpy()
    in_norms = np.stack([l.input_layernorm.weight.detach().to(t.float16).cpu().numpy() for l in net.model.layers])
    post_norms = np.stack([l.post_attention_layernorm.weight.detach().to(t.float16).cpu().numpy() for l in net.model.layers])
    final_norm = net.model.norm.weight.detach().to(t.float16).cpu().numpy()
    signs_h = rht128_signs(hidden, a.seed).astype(np.int8)
    signs_i = rht128_signs(inter, a.seed).astype(np.int8)

    signs_h_gpu = t.from_numpy(signs_h).to(device)
    lm_pm = pack_sym_nest_rht_gpu(net.lm_head.weight.detach().float(), signs_h_gpu, stage_count=3, is_q6k_tier=True)
    lm_c0 = lm_pm.codes[0].cpu().numpy().tobytes()
    lm_c1 = lm_pm.codes[1].cpu().numpy().tobytes()
    lm_c2 = lm_pm.codes[2].cpu().numpy().tobytes()
    lm_s0 = lm_pm.scale0_u16.cpu().numpy().tobytes()

    parts = [
        embed_f16.astype("<f2").tobytes(),
        in_norms.astype("<f2").tobytes(),
        post_norms.astype("<f2").tobytes(),
        final_norm.astype("<f2").tobytes(),
        signs_h.tobytes(),
        signs_i.tobytes(),
        lm_c0,
        lm_c1,
        lm_c2,
        lm_s0,
    ]
    payload = b"".join(parts)
    payload_crc = _fast_crc32c(payload)

    hdr_no_crc = struct.pack(
        "<8sIIIIIIIIffIQI",
        HQSH_MAGIC,
        1,
        vocab,
        hidden,
        inter,
        n_layers,
        n_heads,
        n_kv,
        head_dim,
        eps,
        rope_theta,
        1,
        len(payload),
        payload_crc,
    )
    assert len(hdr_no_crc) == 64
    hcrc = _fast_crc32c(hdr_no_crc)
    header_block = bytearray(4096)
    header_block[:64] = hdr_no_crc
    header_block[64:68] = struct.pack("<I", hcrc)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    pad_len = align_up(len(payload), 4096) - len(payload)
    with open(a.out, "wb") as f:
        f.write(header_block)
        f.write(payload)
        if pad_len:
            f.write(b"\x00" * pad_len)

    print(
        f"Exported HQSH0001 {a.out}: vocab={vocab} hidden={hidden} inter={inter} L={n_layers} "
        f"payload={len(payload)/1e6:.2f} MB aligned={(4096+len(payload)+pad_len)/1e6:.2f} MB crc32c=0x{payload_crc:08x}",
        flush=True,
    )


if __name__ == "__main__":
    main()
