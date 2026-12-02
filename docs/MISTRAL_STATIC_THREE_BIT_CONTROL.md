# Static three-bit rate-allocation control (not a HARP-Q prefix)

After the histogram and balanced-symbol proposals missed their weight
gates, freeze a different comparison. Does spreading the same or fewer
bytes across both gate/up matrices work better than restoring selected
stripes completely and leaving others at native two-bit precision? This
is a **conventional, fixed-width, nonprogressive control**, not a new
HARP quantizer, release-format stage, or standard vendor Q3_K model.
Keep the rest of this same pinned mixed Q4_K_M model unchanged.

Use the original affine metadata for every 256 native Q4_K values. Store
only the top three bits of each original digit, in three little-bit-order
planes; reconstruct q as `2*(q>>1)+0.5`. One level and no residual file.
For each layer/128-row stripe store gate then up, each with its 32,768 B
native metadata followed by three 65,536 B planes. One SHA-256+CRC32C
record per pair. On WSL physically write the bank, check every retained
digit and reread its ordered stream. Charge actual aligned data, index
and manifest even though this control does not need HARP's 448 B mask.

Compare the **entire held odd stripe population**, including purchased
stripes where HARP's error is zero, against the actual 1,904-child
HARP gate/up reconstruction. Weight error is measured at the same
native affine steps (truncated low-bit squared digit error is always
1/4). Require ≥5% less aggregate weight SSE in each role and actual
rounded price at most the original cap before any language run.
If passed, run the same full Mistral A calibration graph on GPU 0
reading only the new packed bodies for these two roles. Compare all
47 observed suffix targets on the same 64 histories against the existing
real external Q4 and the same-price-bound HARP-1904 arm. Check ordered
physical offsets, checksums and the 227 unchanged tensors. Report paired
whole-history bootstrap upper and both halves as on the preceding ladder.
No use of either spent 256-history panel, new weights, timing, deployment
or automatic promotion. A win by the static comparator is not a HARP win.

## Measured on Windows / WSL2, physical RTX 4090 GPU 0

All 14,680,064 native 256-value blocks round-tripped the three retained
bits. For these two roles the bank is 1,644,167,168 B (1,568 MiB) plus a
129,024 B index and 373 B manifest; 1,644,296,565 B logical /
1,644,302,336 B rounded. HARP-1904 reads 1,596 MiB of gate/up payload:
**same cap, not equal prices; static costs 28 MiB less payload per pass.**
Across *all* odd stripes HARP's gate/up SSE was 510.772 / 416.121;
static's was 208.523 / 169.876 (59.175% / 59.177% less).

| Full Mistral-7B-v0.1, calibration A only | PPL ↓ |
|---|---:|
| External native llama.cpp Q4_K_M | 11.80235 |
| Fixed SQ3A0001 gate/up, all other tensors unchanged | 11.94913 |
| HARP-1904, installed parent and purchased children | 12.16844 |

Static vs HARP: **−1.802%** paired relative PPL (one-sided 95% upper
−0.378%; halves −2.622%, −0.976%). Static vs external Q4: **+1.244%**
(upper +1.920%; halves +1.026%, +1.462%). Static is the stronger
byte/quality control on A, **not** a pass of the +1% Q4 margin. The 64
histories were reused calibration inputs, not an independent replication.

WSL2 guest ext4; driver 610.88; PyTorch 2.7.1+cu126; deterministic eager
FP32, TF32 off, 64 × 64 positions, 47 suffix targets/history, no KV
cache, 4 GiB host scope with swap disabled. Untimed (no warm-up or
latency sample). The scorer verified actual CRC32C/SHA for all 3,584
requested extents. An independent audit matched the 64 expanded FP32
gate/up matrices against direct CPU computation from the original GGUF,
all 32 ordered layer read hashes, and the 227 remaining tensor entries
against the prior HARP run. This is a layer-streamed quality comparison;
the byte bill is for gate/up, not whole-model disk use or peak VRAM.

WSL commands in the pinned study environment, in fresh private output
directories, with absolute input paths and GPU 0's UUID mask:

1. In the new bank directory: `scripts/run_static_three.py pack GGUF CRC_LIB`.
2. In its empty `quality/` directory: `scripts/run_static_three.py score INPUTS GGUF GGML CRC_LIB BANK`.
   Keep the existing read-only input boundary and 4 GiB/no-swap scope.
3. In the bank directory: `scripts/run_static_three.py audit GGUF PRIOR_BUDGET_LADDER`.

Only [artifact hashes](evidence/mistral-parent-digit-studies.sha256) are
published here, not model weights or per-history outputs.

### Follow-up: can physical read savings reverse the payload ordering?

Use the sealed HARP-1904 guest-direct receipt, and physically read the
fixed three-bit bank on the same WSL ext4 filesystem. Match its 0, 256 and
512 MiB real, explicit host page-cache allocations and 4 GiB/no-swap
scope. Use aligned 2 MiB-or-shorter O_DIRECT reads, count the cache preload
separately and require an identical delivered-stream SHA-256 at all
budgets. Compare guest payload bytes per pass, not logical estimates,
NAND traffic, GPU memory or token latency. Exclude metadata for both arms.

| Matched real host cache | Static guest reads | HARP-1904 guest reads |
|---|---:|---:|
| 0 MiB | 1,568 MiB | 1,596 MiB |
| 256 MiB | 1,312 MiB | 1,340 MiB |
| 512 MiB | 1,056 MiB | 1,084 MiB |

**Static read 28 MiB less per pass at every capacity.** Warm preloads
were exactly 256/512 MiB for each arm and are not free first-token reads.
Application return bytes matched guest storage counters in every row.
The digest of the delivered three-bit stream matched its sealed pack at
every capacity. The HARP column reuses its hash-verified physical trace;
this is not a contemporary end-to-end latency comparison. Replay with
`scripts/run_static_three.py direct BANK PRIOR_GUEST_DIRECT NEW_OUTPUT`.
