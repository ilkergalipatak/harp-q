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
