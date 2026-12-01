# Actual Mistral MC1 decode on matched target histories

Qualification, before scoring: take row **7** (first row of the sealed
physical 32/source roster) of WikiText then Shakespeare. No fit, redraw
or model download. Start an independent physical worker for each, same
WSL2 RTX 4090 GPU 0, 2 GiB host / zero swap and 1,728 MiB CUDA
allocator limit. Keep the natural dynamic single-slot selector, down MC1
pack, original cgroup, model and kernels. No forced page, rank, oracle
or future target in a routing decision. Score 16 positions from a
single prefill, then **48 single-token CUDA forwards** appending to
the same device KV. Feed only source IDs 0–63; ID 64 is scoring only.

Require bit-identical first-16 physical logits and every ordered page
against that prompt's own previous short worker. For every decode step
verify exact input, full graph, KV length/device, selected extents,
completed reads and corresponding file/H2D charge. Compare with an
actual Q4_K_M control, 33/33 layers on GPU, with the same 16+48
history and reset between requests; reverse request order in fresh
processes. Its prefill must reproduce the earlier 16-wide Q4 control.
Report paired NLL for positions 1–16 and 17–64 separately and the
distance to both archived dense references on identical targets.
Two prompts qualify the measurement; they cannot establish a corpus
quality margin, free-running agreement or an equal-memory speed win.

### Frozen expansion (before reading either sentinel's NLL)

Only if both instrumentation sentinels qualify, retain them as the
first pair and complete the other 31 rows per source from the sealed
short deployment panel: row `16*j+7`, j=0…31. No substitutions, repeated
sampling until success, or interim decisions. The primary endpoint is
**decode only**, 32 rows × 48 positions × two sources (3,072 targets);
the 1,024 prefill targets are an identity control, not pooled in the
endpoint. Use the earlier eight groups of four rows and the same
registered paired bootstrap: eight blocks, PCG64 1607, 50,000 draws,
linear one-sided 95th percentile. Require upper ΔNLL ≤ ln(1.01) on
**both** sources; zero is the superiority boundary, not the margin.
These are streaming measurements on previously used text, not unseen
corpora. Report host/GPU charge, file, H2D and read extents per decode.
Keep the costly jobs serial, isolated and bounded to WSL GPU 0. No new
assets, multi-GPU, public benchmark, or latency clock.
