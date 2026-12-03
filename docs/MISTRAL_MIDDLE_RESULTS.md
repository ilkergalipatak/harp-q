# Mistral: comparing three disk layouts at the same precision

Question: if two readers produce the **same** sequence of Mistral weights,
how much work is saved by putting each residual stage in a separately
addressable record? A whole-group reader and a reader compiled for just
two precision endpoints are deliberately different controls. Here “low”
means the frozen 217-of-448 gate/up allocation, not that the whole model
is W4. All three use the same other weights. This tests weight delivery,
not a different quantizer or the entire original four-stage design.

Pre-result protocols: [physical arms](MISTRAL_MIDDLE_PHYSICAL.md),
[two-endpoint control](MISTRAL_MIDDLE_SEEKABLE.md), and
[causal language crossover](MISTRAL_MIDDLE_HISTORY.md). The protocols
remain byte-identical to their archived copies. No new model or corpus.

## Storage, not timing

Each bank has its own authenticated index, read on each forward. Flat
stores 448 whole high records plus the single affordable low duplicate.
The two-endpoint control stores a whole record for the 217 groups that
never switch; the remaining 231 have a contiguous low record plus an
upgrade. HARP addresses the individual stages. Packing used no free
copies or links to another bank's payloads. Shared common weights, lane
metadata and policy are not charged three times on disk.

| Gate/up bank | Logical file bytes incl. index | Allocated file bytes on ext4 | Index bytes |
|---|---:|---:|---:|
| HARP individual stages | 1,780,891,648 | 1,780,899,840 | 73,728 |
| Flat independent whole groups | 1,779,322,880 | 1,779,326,976 | 32,768 |
| Fixed two-endpoint control | 1,779,367,936 | 1,779,372,032 | 45,056 |

The registered ceiling was **logical** bytes: interpreting that exact
number as an allocated-block cap would put HARP 8,192 B over it. At a
shared ceiling of 1,780,899,840 allocated bytes, even granting flat zero
filesystem overhead buys no better extra view than group 154. Allocated
bytes here are the files' `st_blocks × 512`, not total VHDX footprint.

Serving setup: Mistral-7B-v0.1, WSL2/ext4, physical RTX 4090 GPU 0,
driver 610.88, PyTorch 2.7.1+cu126, deterministic FP32 (TF32 off).
Batch one, development row 0, a 16-token prefill and eight teacher-forced
decode calls with persistent GPU KV. Independent processes, no warm-up
or timing estimator; first use is charged. The process limits were
4 GiB host/no swap and 4 GiB PyTorch GPU reservation allowance. Common
caches held 1,073,479,680 GPU bytes and 400,490,496 RAM bytes. The
additional 210 MiB gate/up cache fills on call 3 (zero-based) and is
released before call 7. Reads are successful guest file `O_DIRECT`
bytes; they are neither raw NAND traffic nor an estimate of latency.

## First two physical requests

| Across the nine calls | HARP stages | Flat whole-group control |
|---|---:|---:|
| Gate/up + index read (B) | 14,172,344,320 | 15,364,505,600 |
| All weight reads incl. shared 6,851,395,584 B | **21,023,739,904** | **22,215,901,184** |
| Gate/up read calls incl. indexes | 8,262 | 3,900 |
| Paid GPU cache hits | 672 stages | 141 groups |
| Guest process `/proc/self/io` read bytes | 21,368,070,144 | 22,216,245,248 |

HARP saved **1,192,161,280 weight bytes (5.366%)** and made more than
twice as many gate/up read calls. The broader guest process counter,
which is not specific to weight files, fell **3.818%** in this pair.
Neither result measures the host SSD's device traffic. Shared startup
reads before the first forward were identical (182,312,960 B) and are
separate in all arms. The kernel read the full common weights required
by the live graph; no modeled common denominator was added.

The independent auditor reconstructed every gate/up extent and hit in
order, checked cache exit at zero, and found 128 matching full FP32
matrix hashes (two regimes × two projections × 32 layers), 576 matching
projection output hashes, and identical vocabulary scores, top token,
observed-target loss and KV content across all nine calls. Those 576
projection outputs are **not** 576 independent tokens. The nine losses
matched the independent layer-major graph within 2.79e−6 absolute NLL.

To verify this pair, check the [physical ledger](evidence/mistral-middle-physical.sha256)
from `middle-live.0ta7Ba`. In its `physical.bkW0Fq` child, with the study
environment from the launcher:

```sh
sha256sum -c --quiet live-pins.sha256
mapfile -t pins < <(cut -d' ' -f1 live-pins.sha256)
"$py" audit_middle_physical.py "${pins[@]}" | cmp - report.json
```

The receipts include allocated-block counts; on another filesystem,
recheck frame and index identities and record new allocation receipts,
not a copy of the old host's physical evidence. Launch scripts use a
fresh output directory and refuse to overwrite a sealed run.
