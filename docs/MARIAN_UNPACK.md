# Does a single GPU unpack-and-scale kernel improve actual Marian decoding?

Prospective, before building/timing the candidate. The WSL [fetch split](MARIAN_FETCH_SPLIT.md)
left only ~6% of the decoder in preadv, while unpack-and-scale itself used
~12% of the fenced decoder time. Replace only the eager digit extraction,
signed conversion and scaling of a *selected* W6 band. Keep the original
FP32 multiplication order, matrix-vector product, residual addition, W4
base, GPU KV, file authentication, packet sizes and 2 GPU / 4 host cache
slots per layer. No expanded band cache, new model, data or tuned placement.

First admit the compiled SM89 operator against independent expected FP32
bits and the eager implementation for all 256 packed byte patterns, all
four lane positions, signed zeros and extremal FP16-derived scales on a
non-default CUDA stream. No benchmark timings from this gate.

Then run the complete sealed 256 WMT24++ sentences (170 documents) with
each of three physical policies: eager wide, fused wide, folded static.
Twelve fresh WSL GPU 0 scopes: first free greedy translation, then the
matched teacher history, each in order E/U/S/S/U/E. Forward panel for
the first three processes, reverse for the last three; unchanged first two
canonical warm-ups, excluded from estimates. Batch one, 4 GiB host/no swap,
cold per-sentence code tags and no internal profiling fences. Admit idle GPU
before **each** worker. Require every old output, stop, band, source, range
and byte receipt including teacher loss bits versus that arm's own sealed
qualification. Check actual fused launch count (all six layers, all steps
including warm-ups), library identity, fixed memory caps and no increase
in paired peak Torch allocation vs eager. Report setup, host and GPU peaks
separately; these are not total WDDM-client VRAM limits.

Primary endpoints: free sentence elapsed time and matched subsequent
teacher-call time. For each compare fused/eager and fused/static **in these
same runs**. Report pooled mean, p50, p95, both round ratios and paired
95% document bootstrap interval (5,000 draws, prior seed 620429). Retain
the candidate as a faster dynamic implementation only if on both primary
endpoints each round's fused/eager mean ratio ≤0.95, its upper interval
<1, and the pooled p95 does not grow. Report the static gap even when
unfavorable: static has a different quality/placement policy. No external
engine or new quality-replication claim. Never admit a failed numerical
run on the basis of a good timing.

### Secondary question, frozen before the first teacher clock

Does the time saved per matched decoder call depend on whether any of
the six residuals came from file? Use **only the same two teacher
rounds**, omitting sentence starts, with bins taken from the original
qualified source traces, never from timings. Split into GPU-only,
RAM/no-file, 1–3 file misses, and 4–6 file misses. Reconcile bin counts
and summed times to the primary full-panel endpoint. Report counts,
documents, both paired round savings and pooled mean/p95 per bin;
less than 200 distinct positions or 32 documents is descriptive only.
One predeclared interaction: absolute saving (eager minus fused
ms/call) on **any-file minus no-file** calls. Paired 170-document
bootstrap, 5,000 draws, seed 620432, keep both orders and all positions
of each drawn document. Only describe a directional interaction if
both round effects and the entire 95% interval agree and both groups
meet support. This compares full decoder intervals on observed groups,
not isolated kernel or causal storage effects; it cannot rescue the
primary gate. No additional GPU workload.

### Reproduction

Use the same model, WMT panel, two warm-ups and sealed `cache-v1`,
`static-physical-v1`, `free-v1` and `fetch-split-v1` studies as the
[previous physical clock](MARIAN_POLICY_CLOCK.md). In the existing WSL
GPU 0 environment use an explicit SM89 CUDA build and a fresh `OUT`.
Do not run another inference or regression concurrently with a clock.

```sh
export PYTHONPATH=src:scripts
python scripts/verify_marian_unpack.py "$UNPACK_SO" > "$OUT/operator.json"
python scripts/run_marian_unpack_clock.py "$ROOT" "$SRC" "$MAR" "$OUT" "$CRC_SO" "$UNPACK_SO"
python scripts/audit_marian_unpack_clock.py "$MAR/wmt-study" "$OUT" "$LEDGER_SHA" > "$OUT/result.json"
python scripts/audit_marian_unpack_tiers.py "$MAR/wmt-study" "$OUT" "$RESULT_SHA"
```

The last two commands also run without CUDA on an independent machine.
The primary auditor takes the SHA of the **ledger**, the secondary auditor
the SHA of the **primary JSON**. Both need the original qualified traces
from the parent study; neither can reconstruct a missing GPU timing from
aggregates. The source bins were fixed from those older receipts:
57 GPU-only, 850 RAM/no-file, 13,056 with 1–3 reads and 3,996 with 4–6
reads (17,959 distinct continuation positions). GPU-only is below the
registered support threshold.

### Result: keep the faster dynamic kernel; folded static still wins on latency

All 12 WSL2/ext4 GPU 0 scopes completed, batch one, two CPU threads, 4 GiB
host/no swap, RTX 4090 driver 610.88, torch 2.7.1+cu126, CUDA toolkit 12.9
SM89. The standalone operator matched all 131,072 independently computed
FP32 values bit-for-bit and matched the eager CUDA result. On the real checkpoint both dynamic modes
retained every selected band, source, byte range, greedy ID, stop and
teacher loss bit. Each fused traversal actually launched 105,408 operations
in free mode or 109,998 in teacher mode, including warm-ups. Per scored
traversal the dynamic/folded free step counts were 17,464 / 17,169; the
matched teacher counts were 18,215 / 18,215, including 256 sentence starts.

| Endpoint (pooled mean / p50 / p95, ms) | Eager dynamic | Fused dynamic | Folded static |
| --- | ---: | ---: | ---: |
| Free sentence (512 observations per arm) | 470.15 / 464.43 / 975.79 | 411.81 / 396.87 / 834.62 | 240.11 / 235.76 / 491.71 |
| Subsequent matched teacher call (35,918 observations per arm) | 7.114 / 6.965 / 8.832 | 6.325 / 6.203 / 7.827 | 3.714 / 3.664 / 4.059 |

Fused/eager mean ratios by round were **0.8841, 0.8679** (free) and
**0.8925, 0.8859** (teacher); pooled document-bootstrap intervals
[0.8677, 0.8840] and [0.8834, 0.8949]. Both registered endpoints pass.
Mean reductions were 12.41% and 11.08%. Against folded static, however,
fused mean ratios were **1.7151** [1.6870, 1.7477] and **1.7031**
[1.6943, 1.7128]; both orders favored folded. Do not confuse faster
unpacking at identical quality with a joint win against a different
policy. The [previous quality comparison](MARIAN_POLICY_CLOCK.md) still applies.

The two dynamic arms requested exactly the same optional file/H2D bytes:
1,719,705,600 / 2,129,723,392 in free mode and 1,922,785,280 /
2,348,384,256 on teacher histories, per scored traversal. Folded requested
zero optional bytes during decode, not zero at setup. Fused peak Torch
allocation was 376,357,376 / 373,850,112 B (free / teacher), slightly below
the corresponding eager 376,616,448 / 374,109,696 B; folded peaks were
350,798,336 / 348,291,072 B. Host peaks across scopes were
946,098,176–1,110,687,744 B. Setup outside the clock: eager 321–334 ms,
fused 316–337 ms, folded 164–269 ms. Neither Torch peaks nor guest
file bytes are whole-client VRAM or NAND traffic.

### Secondary result: no demonstrated dependence of the saving on file misses

| Six optional band sources | Positions / documents | Eager → fused mean ms | Eager → fused p95 ms | Mean ms saved per round |
| --- | ---: | ---: | ---: | ---: |
| GPU only | 57 / 38 | 5.672 → 4.954 | 6.638 → 5.739 | 0.708 / 0.728 |
| RAM present, no file | 850 / 160 | 5.916 → 5.134 | 6.776 → 5.798 | 0.807 / 0.758 |
| 1–3 files | 13,056 / 170 | 6.945 → 6.156 | 8.460 → 7.430 | 0.762 / 0.816 |
| 4–6 files | 3,996 / 170 | 7.938 → 7.150 | 9.709 → 8.591 | 0.762 / 0.814 |

The any-file minus no-file saving was **+0.0106 ms/call**, interval
[−0.0427, +0.0695], with opposite signs across rounds (−0.0387,
+0.0599). The small GPU-only group is descriptive. Counts and nanosecond
totals reconcile to the full teacher clock. This is not a test that disk
has no cost: it asks whether **this unpacking change** saves more at
observed file-miss positions.

Primary registration `a2eafb8`, worker/auditor `7bc0fe2`; secondary
registration `f30ffce`, analyzer `34a8496`. The independent Mac replay
of raw GPU periods matched the WSL primary and secondary JSON byte for byte. The
post-clock WSL suite passed all 1,144 tests with no skips.
[Evidence pins](evidence/marian-unpack.sha256).
