# 32 prompts per source: actual streamed MC1 vs Q4_K_M

This is the [registered short-prompt replication](MISTRAL_MC1_PHYSICAL_PROMPT_Q4.md#next-registered-deployment-quality-panel-no-scores-opened).
It estimates next-token loss at the first 16 causal positions, not
continuation quality, resident model size, or inference speed.

**Physical control:** GPU 0, WSL2/ext4, RTX 4090, driver 610.88,
PyTorch 2.7.1+cu126, batch one, eight CPU threads. Only natural
dynamic-retain, host cgroup 2 GiB, zero swap, GPU allocator cap
1,728 MiB (not whole-client VRAM). Same pack, kernel and single GPU slot
as the source experiment. A fresh physical process is given 16 inputs
and horizon one; it emits one token and retains every causal-position
logit and all ordered selections. Never provide the seventeenth ID or
any reference rank to a worker; no warm-up or latency interpretation.
On Shakespeare 64 its 512,000 FP32 scores, all 512 ordered layer choices
and prefill logical receipts matched the original four-token worker's
prefill exactly, including 19,996 actual read extents and 5,902,041,088
file / 5,788,270,592 submitted H2D bytes. Host cgroup peak reached its
hard limit; no OOM/swap. Independently replayed on Mac.

**Expansion:** run `launch_qcompact.py down-free4` with the original
quarter paths, `--mc1-quarters --mc1-deployment32 sentinel`, then
`--mc1-quarters --mc1-deployment32 panel --deployment-sentinel-ledger SHA`.
The launcher rechecks the sentinel before expansion. Execute WikiText
and Shakespeare alternately on GPU 0, no drop/retry based on rank or NLL.
Seal all result, scope and stream records; audit actual prefill
reads/H2D from the selected pages (exclude any injected-band study).
The Q4 control reuses the verified `quality16` executable and model, 33/33
layers on GPU. Eight batches of eight independent requests, then all 64
in reverse group and request order in eight more fresh processes. Check
every FP32 bit after reversing. Score the same 1,024 true next-token
targets. Q4 is fully GPU-resident: not a matched-memory comparison.

**Replay:** `scripts/audit_mc1_deployment32.py WORK QUAL MIDROOT CONFIRM SENTINEL_LEDGER_SHA`.
`scripts/score_mc1_deployment32.py audit WORK QUAL MIDROOT CONFIRM
PHYSICAL_LEDGER_SHA Q4_RECORD_SHA SCORER_SHA` reconstructs the final
paired decision from raw archives without a GPU or weights. The study
directory is `quarters-v1/deployment32-v1`. Measured scores and weights
remain outside Git; [evidence pins](evidence/mistral-mc1-deployment32.sha256).

### Result: favorable mean on both sources; joint short-prompt gate failed

All 64 new physical workers completed without substitution. Each row
contributed 16 next-token targets. There were 512 targets per source.
The matched-width Q4 control gave identical FP32 bits in both orders
for all 32,768,000 scores per order. Relative PPL is
`100 × expm1(mean paired NLL difference)`; negative favors HARP-Q.

| Source | HARP−Q4 nat/target | Relative PPL | One-sided 95% upper | Lower-loss prompts | Within +1% margin? |
|---|---:|---:|---:|---:|---|
| WikiText | −0.041604 | −4.075% | −1.365% | 16/32 | Yes |
| Shakespeare | −0.024786 | −2.448% | +1.562% | 17/32 | No |

The previous four-prompt Shakespeare estimate (+12.37%) did not
replicate in sign. The preregistered joint decision is **do not
advance**: with only eight blocks per source, the Shakespeare data
are compatible with a loss beyond the allowed margin. This is not
evidence that HARP-Q was worse on average. Do not combine the pilot
and replication or claim a general quality, free-generation, or
matched-budget speed win.

File receipts and H2D submissions matched the actual selected pages
on every prompt. Each cold 16-input request consumed 5,902,041,088
file bytes and 5,788,270,592 H2D bytes; fragmentation varied from
18,483 to 20,156 completed read extents (1,241,295 total). File bytes
are not a hardware NVMe counter and these are not per-decode-token
figures. Peak host charge was 2,015,358,976–2,147,483,648 bytes;
maximum PyTorch reservation was 1,717,567,488 bytes. Neither the fixed
stage budget nor this allocator peak is a cap on the whole GPU client.

Independent Mac replay started from the compressed raw HARP-Q and Q4
outputs, not the WSL summaries. All discrete fields matched and the
largest absolute floating-point difference was 1.78e−15. Direct FP64
aggregation of the paired targets and a separate seeded resampler
reproduced the registered bounds. As a sensitivity check, exact enumeration
of the 6,435 multisets in the eight-block bootstrap (weighted by their
multinomial counts, total 8^8 ordered draws) gave −1.357% and +1.551%:
same decision without Monte Carlo sampling noise. Top-1 predictions
agreed with Q4 at 449/512 and 428/512 positions respectively; agreement
with another model is not accuracy against the text.

### Position control (registered before opening the 64 new physical losses)

Keep the model, pack, natural selector, source tapes, 64-window batch and
64-input width of the historical dense quality reference fixed. Disclose
the 64 target losses per window; before expanding past chunk zero on
either source, require the two new workers to reproduce every archived
window mean, ordered selector hash, page/extent count, call and depth.
Stop on mismatch. Re-score the existing raw 64-wide Q4 logits against
their original IDs and verify all previously archived window means and
placement records. No new model, text, tuning, or latency gate.

Report mean paired NLL separately over positions 1–16 and 17–64 for
all 512 windows per source and for the preselected 32. Check that the
1:3 weighted means reproduce the full-window delta. On those same 32
windows decompose streamed short-minus-Q4-short as dense prefix delta
+ (streamed short HARP minus dense prefix HARP) + (dense prefix Q4
minus short Q4). This describes position, sampling and execution-shape
differences; none alone establishes a causal context-length effect.

Secondary descriptive check, specified after the 16-wide primary result
and before inspecting the new 64-wide position losses: on each source
compare short vs long **at each identical target**, separately for
HARP-Q and Q4. Report mean absolute and worst absolute NLL differences
alongside signed mean. This guards against cancellation; no new gate.
