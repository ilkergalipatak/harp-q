# Mistral compact missing-tail decoder: real incremental qualification

Freeze before new forwards. Use only qlang training row 0 (no outcome-
based choice). First 16 input IDs as one prefill, 48 sequential
teacher-forced decode steps, then four single-position forwards consuming
the previous argmax. Ordinary and learned use the same W6 gates, W8
attention, up 59/448 and down 112/224, learned table frozen from even
weights, unchanged MC1 upper values. Freeze capacities: WSL2 GPU 0,
2 GiB/no-swap host, 1,728 MiB CUDA allocator; deduct 8 MiB from both
weight pools for the new pinned/device staging and startup table.

Build opt-in sidecars from every authenticated source chain, exactly 32
files, not an alternate weight fit. Compare layers 0 and 1 with existing
sealed sidecars. Expose to serving only the mandatory down stages,
authenticated sidecars, regular gate/attention prefixes and grouped up
pack. Do not expose full down upper frames, BF16 projections, the array of
target IDs or the publication reserve. No new downloads.

Require 224 ordered projections per forward; CUDA KV throughout (64
tensors, advancing length); checked exact selected extents and prefix
file/H2D charges at every call; charge one 4096 B startup table per
arm (identity for ordinary). Separately record row, up, down and
resident-cache charges. Both may request different IDs but the same
quota. For each of 64 matched positions compare next-target NLL with
the already sealed independent full-frame qlang dense row in its own
arm. Suffix qualification threshold: mean absolute NLL difference
≤0.03 and maximum ≤0.15 nats. Never force dense routes to pass.
One trajectory cannot show general language improvement. Forward wall
times include validation and single-arm order: descriptive only, not
a calibrated speed comparison. Count actual O_DIRECT successes, not
physical NAND activity or inferred PCIe bandwidth.

Secondary arithmetic check (frozen before opening first-run scores):
for each finished arm replay its 68 actual input IDs and complete packet
decisions through ordinary FP32 matrix multiplication, reconstructing
from the original complete frames, never from the sparse reader. Include
the four self-fed positions. Expect max per-position RMS logit error
≤0.01 and the same top prediction at each free step; report any exception.
Also compare the replay's own proposed addresses to the supplied
addresses (descriptive, no forcing in the serving worker). This conditional
test isolates arithmetic and cannot replace the natural-route primary.

If both arms pass these checks, add a descriptive same-cap comparator
on the identical 16+48+4 schedule: full final down stage through the
qualified fused full-MC1 operator; no down-sidecar reads or table upload.
Keep up quota, gates, attention, embedding and both cache sizes fixed;
derive slots anew for the larger down payloads. Count actual warm and
cold bytes (not traffic projected from deleting half a matrix). Compare
NLL only on the matched 64 targets. One fixed-order run per arm is
not a crossover speed result or an external Q4 comparison.
