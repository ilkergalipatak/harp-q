# From request launch to first emitted Mistral token

Use the existing 16-ID qlang fit prompt; no additional models, panels or
weights. WSL2, RTX 4090 GPU 0, fresh process and GPU weight cache on every
request, 2 GiB host/no swap, unchanged 1,728 MiB CUDA allocator. Verify a
private installation against the sealed catalog once. W = per-request
whole-sidecar SHA; J = catalog + file kinds/sizes at admission, SHA/CRC
on every selected body before GPU use. Both serve the same learned,
union-prefill down operator and read the identical required prefixes.
Do not modify the existing installation. Default research launcher stays W.

Qualify first: healthy scores and natural ranks must match all 16 positions
of the prior learned fit control. Omit only layer 31's optional down file:
all 32 layers must execute, no bytes copied/read for that optional file;
check the resulting 16 × 4,096 local outputs on the exact live inputs
against an independent FP64 multiply of the authenticated corrected
lower prefix (rtol 2e-4, atol 2e-4). Separately damage a private layer-0
sidecar's selected payload and require failure before any token emission.

Then run four adjacent pairs in WJ, JW, JW, WJ order. Before each period,
evict *only* all 32 owned sidecar copies from the WSL guest page cache
and check every page with mincore. Do not purge system caches or call
the NVMe media or the entire model cold. Primary measure: an external
WSL process starts a monotonic timer before spawning the Python launcher
and stops at receipt of its first flushed greedy token ID. Includes Python
startup, catalog and sidecar admission, worker setup, prefill and IPC;
excludes evidence saving/teardown, SSH and tokenization. Archive the
component clocks and actual sidecar bytes scanned/read, separate
supervisor and worker. Require identical scores, routes, inputs and
packet receipts. Claim an internal TTFT win only if J improves ≥5% in
*every* pair; no p95 or population inference from four pairs.

## Result: removed a real read, not a reliable 5% TTFT win

WSL2 kernel 6.6.87.2, ext4, driver 610.88, Torch 2.7.1+cu126,
Mistral-7B-v0.1, batch 1. The external client received ID 28705 on
every healthy request. All 512,000 FP32 logits, up/down ranks, logical
file ranges, transfers, model inputs and placement matched the archived
2 GiB control. Each new timed process admitted zero swap, no OOM, and
reserved 1,709,178,880 CUDA bytes. This is not board-wide VRAM.

| Order | Whole TTFT s | Selected TTFT s | Change |
|---|---:|---:|---:|
| W J | 15.650 | 14.767 | −5.65% |
| J W | 15.382 | 14.935 | −2.90% |
| J W | 15.238 | 14.951 | −1.88% |
| W J | 15.506 | 15.017 | −3.15% |

114,784 private WSL guest pages were verified nonresident before every
timed launcher. Whole admission scanned **470,155,264 bytes** at
284–306 ms; selected admission scanned **zero sidecar content bytes**
at 0.142–0.145 ms. The launcher's guest kernel read-byte increment
independently gave those same byte counts. Both workers still needed
**469,565,440 down-sidecar file bytes** for the 16-token prompt:
the union genuinely selected 7,159 of 7,168 bodies. The saving is the
*duplicate pre-scan*, not eliminating all those first-use reads.
No universal startup or speed claim. Keep W as default for historical
reproduction; J is an opt-in for selected verification and missing-file
semantics, not a promoted fast default. This experiment covers the
grouped prompt path, not missing mid-decode or persistent client serving.

With just layer 31's optional file absent in the isolated filesystem,
the 32-layer worker charged zero upper reads/uploads for that layer,
passed its live GPU KV checks, and its 65,536 lower-only outputs passed
the independent full-frame FP64 multiply (max absolute error
1.34746e−6). Conversely, damaging the first byte of each band in a
private layer-0 file left its size/header intact; the worker rejected
a selected band's integrity, emitted no token and wrote no success result.
The 470 MB full install check is charged once, not removed from existence.

Recovery: WSL `first-token-v1`; call `study_mistral_admission.py` with
phase `setup`, `qualify`, `witness`, then `time`, followed by
`audit_first_token_admission.py --timed STUDY OLD_B1_QUEUE INSTALL_SHA
FALLBACK_SHA GOLD_SHA ELEVEN_ORDERED_CLIENT_SHAS`. The first three
client hashes are healthy, missing, corrupt; then p0–p7. The optional
`--first-token-admission selected` on the existing launcher needs
`--arms learned-prompt-union`; `--capture-gap` is diagnostic only.
Mac replay matched the WSL verified JSON byte for byte.
[Source and result seals](evidence/mistral-first-token-admission.sha256).

### What “load only what is needed” means in these recordings

We counted distinct **(layer, optional down band)** pairs, not whole-model
weights. For the fit prompt and the two 2 GiB development prompt recordings
from the [self-fed study](MISTRAL_RANK_BUDGET.md), the complete 16-token
unions reproduced every physical guest file extent and its length in all
32 layers. The intermediate columns below replay prefixes of each recorded
rank tape; they are not separate short-prompt timing measurements.

| Distinct bodies out of 7,168 | First token | First 4 | First 5 | All 16 | Actual grouped file bytes |
|---|---:|---:|---:|---:|---:|
| Fit | 3,584 | 6,427 | 6,710 | 7,159 | 469,565,440 |
| Development row 0 | 3,584 | 6,220 | 6,483 | 7,158 | 469,499,904 |
| Development row 32 | 3,584 | 6,433 | 6,693 | 7,149 | 468,910,080 |

All three first cross 90% by the fifth prompt ID. At 16 tokens the
unions cover **99.73–99.87%**; only currently required bodies were
read, but almost all are required by *some* prompt token. Across the
two development runs' 96 subsequent width-one decode steps, exactly
3,584 bodies per step were needed and billed (112 of 224 per layer).
This is selected guest-file traffic, not whole-model resident bytes,
physical NAND consumption or a speedup. No future ID supplied the mask.
Replay: `audit_mistral_prompt_coverage.py FIRST_TOKEN_ROOT RANK_BUDGET_ROOT`.
