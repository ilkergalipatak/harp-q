# HARP-Q On-Disk Formats & Architecture

Every HARP-Q pack format obeys four strict invariants:

1. **4096-byte Sector Alignment:** Every binary header, trunk section, weight tile, expert packet, and embedding row is padded to 4096-byte boundaries for zero-copy Linux `O_DIRECT` DMA and `io_uring` transfers.
2. **Progressive `2+2+2+2` Bit-Planes:** Weights are quantized in ordered 2-bit residual stages (`s0` = 2-bit base `p1`, `s1` = +2-bit residual `p2`, `s2` = +2-bit `p3`, `s3` = +2-bit `p4`) using Randomized Walsh-Hadamard Transforms (`RHT-128` or `RHT-32`). Stage `n` builds strictly on stages `0..n-1`; `s0` alone is always executable.
3. **Hardware CRC32C Integrity & Graceful Fallback:** Every packet header stores a Castagnoli CRC32C checksum verified via SSE4.2 (`_mm_crc32_u64`). If an optional residual stage (`s1+`) is missing or corrupt, the runtime degrades cleanly to the verified lower prefix without crashing.
4. **Zero Host-RAM Weight Mirror:** Embeddings (`token_embd_f16.bin`) are demand-read per token (1–3 sectors) and inactive experts/layers remain strictly on NVMe, keeping Host RSS at `0.17–0.56 GB`.

---

## Format Summary

| Format Magic | Target Models | Native CUDA Engine | Key Design |
|---|---|---|---|
| **`HQSP0001` / `HQSP0002`** | Standalone progressive linear/dense models (`Mistral-7B`, `Qwen2.5`, `Qwen3`) | `harpq_run` | 4-stage progressive (`g=128` `RHT-128` or `g=32/64` `RHT-32/64`), Ada `sm_89` pipelined `cp.async` INT8 (`Q8_128`) & FP16 MMA prefill (`+10%–+38%` vs `llama.cpp`), in-register FlashAttention-2, live mid-generation tier switching (`p1`–`p4`). |
| **`HQDN0001`** | Dense Transformers (`Llama-3`, `Mistral`, `DeepSeek-R1-70B`, `Muse-Glimmer-1.5-30B`) | `harpq_run_dense_stream` | Double-buffered `O_DIRECT` layer streaming with concurrent `s0+s1` fetch + parallel GF(2) CRC32C, zero-byte RMSNorm outlier folding, `DRAFT`/`VERIFY` speculative primitives, and backward-compatible v2 extensions (`Muse-Glimmer-1.5`: 3:1 SWA-2048 ring + NoPE global layers, weightless QK-Norm × `3.87`, sigmoid attention gating, centered post-norms, 4096B-aligned embeddings, padded `lm_head`, and `tanh` logit softcapping). |
| **`HQDN0002`** | Dense Transformers (`hidden % 4096 == 0`) | `harpq_run_dense_neuron` | Exact `8,192 B` (`2×4096 B`) per-neuron packets fetched dynamically via raw Linux `io_uring` (`QD=128`, gap-coalesced) after `gate_p2` Top-K neuron selection. |
| **`HQMOE001`** | Standard Sparse MoE (`Qwen3-MoE`, `Mixtral`) | `harpq_run_moe` | Resident shared trunk + VRAM L1 expert cache with progressive `prog_p1_hot_p2` / `paged_p2` / `paged_p1` tiers and demand-read `token_embd_f16.bin`. |
| **`HQQW4001` / `HQMTP401`** | `Qwen4-35B-A3B` (`qwen4exp`, `35B` + `20B` PLE) | `harpq_run_qwen4` | 30 Gated DeltaNet (chunked WY Tensor Core prefill) + 10 QSA (`q8_0`/`k8v4`/`q4_0`/`k4v2`/`rht2` compressed KV + CUDA Driver API VMM `--kv-grow` up to `1M` native context + `kpool=4` Top-512 sparse indexer), Hyper-Connections (`hc=4`, `Q8_128`), native Linux AIO (`QD=512`) `O_DIRECT` zero-VRAM/zero-page-cache PLE n-gram reader, 256-expert progressive MoE (`s0`/`s1`, `__dp4a` + `BN=32` INT8 MMA), zero-extra-VRAM progressive `s0+s1→s2` pruned `lm_head`, CUDA Graph decode/verify, confidence-gated native `blk.40` `MTP6` (`HQMTP401`), native Apache-2.0 `DFlash2` Q8_128 block-diffusion drafter (`--dflash2-dir`), and adaptive n-gram lookup. |
| **`HQGOE001`** | OpenAI `gpt-oss` (`20B` / `120B` MoE) | `harpq_run_gptoss` | Zero-padding `g=32` `RHT-32` (`MXFP4`/`BF16` native GPU dequant), FP32 residual stream, YaRN RoPE, alternating SWA `128` + full attention with per-head `attn_sinks`, clamped SwiGLU, split-pool `paged_prog_p1_p2`. |
| **`HQGLM001`** | `GLM-5.3` (`744B` MoE + Absorbed MLA) | `harpq_run_glm5` | Matrix-absorbed compressed MLA KV cache (`576` FP16 dims/layer = `184 MB` for 78L × 2048), 3 leading dense layers + 75 MoE layers (`19,200` experts), batched MoE prefill (`--batch-prefill`), and multi-GPU full layer-pipeline (`--peer-gpus`). |
| **`HQMTP001`** | `GLM-5.3` native `blk.78` MTP head (additive sidecar) | `harpq_run_glm5` (`--mtp-k`) | Self-contained 132-byte header + 19 trunk sections + 256 routed experts (`~5.1 GB`) dropped cleanly into an existing `HQGLM001` pack directory. |

---

## Standard Pack Directory Layout

```text
my-model.hq/
├── manifest.json           # Model geometry, format magic, stage packet sizes
├── tokenizer.hqtok.json    # Portable pure-Python BPE / SentencePiece tokenizer
├── trunk*.bin              # 4096B-aligned resident attention/norm/router/lm_head trunk
├── token_embd_f16.bin      # 4096B-aligned per-row FP16 embeddings (demand-read from SSD)
├── rht_signs*.bin          # Deterministic +/-1 Hadamard sign vector
├── experts_s0.bin          # (or layers_s0.bin) 2-bit base stage packets + 64B CRC32C headers
└── experts_s1.bin          # (or layers_s1.bin) +2-bit residual stage packets (optional)
```
