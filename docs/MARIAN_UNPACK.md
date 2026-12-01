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
