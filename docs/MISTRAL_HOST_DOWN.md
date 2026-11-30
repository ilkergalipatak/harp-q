# Can a compact RAM dot replace the 32 large-budget Mistral down uploads?

Protocol fixed before collecting host-dot timings. No extra checkpoints,
new quantizer, policy tuning, or model-family promotion. This is a batch-1
boundary experiment, not language quality or full-model decode throughput.

Use the same two 12-ID requests, frozen 28 W6 + 4 W8 down projections and
large row/scan policy as [the residency study](MISTRAL_ROW_RESIDENCY.md).
Capture all 32 actual FP32 inputs and outputs at each forwarded position
and verify the logits and page choices against the archived packed witness.
Keep other activations and KV on GPU. Admission from sealed HQRA must verify
the complete planned prefix. Only its private warm RAM representation changes;
no expanded dense weight cache, extra resident weight bytes, disk format or
activation quantization. Time repacking separately.

Compare one complete 32-layer sweep at a time, starting with input on GPU
and ending with result ready on GPU. Include D2H, host dot, tiny return H2D
and synchronization. Controls use the original compact CUDA kernel with
(a) normal pageable RAM → pinned staging → CUDA and (b) already-pinned RAM
→ CUDA. Hold all 32 matrices in their respective representation to avoid
timing a hot single matrix. Two isolated runs per arm, reverse arm order;
same two warm-up sweeps per client followed by all 12 positions on each
panel. Report mean and p95 of sweep wall time and physical payload totals;
an observed p95 of a small fixed panel is descriptive. Eight CPU threads,
4 GiB no-swap guest cgroup, one physical RTX 4090. Each CPU result must
be finite with relative L2 ≤ 1e−5 and max abs ≤ 2e−4 × max(1, max abs
reference); original GPU paths must reproduce the captured bits. Proceed
to a full-model timing only if the warm host arm is ≥10% faster in both
mean and p95 than the staged path on both panels, and no slower on either
metric than the ready-pinned control. Keep comparison order visible.

Full-model follow-up, fixed before measuring. Compare the large row/scan
GPU control with host down under identical 4 GiB / zero-swap cgroups,
2 GiB retained host pool, 3264 MiB GPU allocator limit, eight CPU threads,
same panels and reversed process order. Cold token uses ordinary GPU
admission; repack into the *existing* down RAM slot. Warm hits transfer
only FP32 dot operands. Compare positions 4–11 (as in prior residency
study), region/file bytes, actual GPU/RAM pool lengths, vocabulary argmax,
max logit error, and identical ordered vs unordered selected-page sets.
Require unchanged argmax, max abs logit error ≤2e−4, unchanged selected
sets, and ≥10% warm mean/p95 savings on *both* texts for the narrow
same-budget gate. Report bitwise or ranking differences even if tolerated.
This does not replace independent text or the external Q4 comparator.
