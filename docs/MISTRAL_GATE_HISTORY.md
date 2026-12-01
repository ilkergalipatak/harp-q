# Mistral calibrated gates: full-model incremental development control

Freeze before execution. Two independent end-to-end development sentinels,
rows **0 and 63** of the previously scored `PROMPT_DEV` panel, by index
only. Pair original MC1 with the sealed gate-only W4 fit; AB on row 0, BA
on row 63. Do not choose new inputs on the basis of the outcome.

- 16-token prefill followed by 48 forced single-token updates. The final
  label is never sent. Recreate a fresh 2 GiB/no-swap worker and GPU 0
  packet cache per physical history. No full panel or BF16 checkpoint
  visible in the worker. Same CUDA allocator limit, static tier placement,
  MC1 down, live 59-band up rule and row-demand embedding on both arms.
- Replace only the 32 gate matrices, at the same W4 prefix. Authenticate
  actual read frames against the chosen manifest; check per-step served
  gate order/depth and tier, all CUDA KV lengths, base and full file/H2D
  totals. The number of selected read extents and page identities may differ.
- Independently run incremental forwards on the same input IDs in a
  numerical reference with expanded ordinary and MC1 weights, separate
  from the compressed fused production path. Report suffix absolute target
  NLL differences, logit RMS and page identities. Qualification needs mean
  absolute NLL difference ≤0.01 nat and logit RMS ≤0.01 at ≥99% of
  positions within each of the four histories. No requirement of identical
  floating-point arithmetic or exact top-k ties.
- Report paired suffix delta for each row and for these 96 targets together.
  Compare descriptively to matched-history fully resident llama.cpp Q4_K_M.
  Two histories do not establish statistical superiority, population
  non-inferiority, or speed. Do not open prior external evaluation panels.

## WSL2 result: the physical path qualifies; Q4 still leads

Four new Mistral-7B-v0.1 sessions on RTX 4090 GPU 0 completed. Each
session kept KV on device through one 16-token prefill and 48 single-token
updates. These were **teacher-forced, matched histories**, not four
independent prompts, and not free-running generation. For each row, both
arms had the same 2 GiB/no-swap host limit, 1,728 MiB CUDA allocator limit
(not a whole-client VRAM measurement), and identical traffic budgets.

| Development row | Paired decode targets | Fit − original, mean NLL (nat) | Fit vs original, relative PPL | Fit vs Q4_K_M, relative PPL |
|---|---:|---:|---:|---:|
| 0 | 48 | −0.028603 | −2.820% | +4.015% |
| 63 | 48 | −0.005852 | −0.583% | +1.328% |
| Both | 96 | −0.017228 | −1.708% | +2.663% |

Percentages are `100 × expm1(mean paired NLL difference)`, not the
arithmetic mean of row percentages; lower is better. Original MC1 was
+4.447% versus fully resident llama.cpp Q4_K_M on the same suffixes.
Q4 reproduced its logits in reverse row order. Independently recomputing
the target likelihoods using log-add-exp agreed with the primary audit
within 6e−13 nat. Prefill is a separate diagnostic: fit minus original
was −0.122959 and +0.032102 nat respectively, not uniformly better.

- **Numerical fidelity:** all four histories qualified against their
  independently expanded-weight, incremental reference. Worst positional
  logit RMS was 6.80e−6; worst session mean absolute suffix target NLL
  difference was 8.36e−7 nat. All 256 top-1 predictions agreed. All
  8,192 position-layer records selected the same page sets as their own
  reference; eight ordered lists differed only in rank.
- **Actual packet path:** every one of the 32 gate requests on each of
  the 49 forwards per session reconciled with its manifest and serving
  tier. Each decode update read **3,475,251,200 logical framed bytes**
  from the weight files and transferred **3,803,717,632 bytes** from host
  to GPU, identically on both arms. Per prefill: 5,902,041,088 file bytes
  and 5,788,270,592 H2D bytes. Extent counts need not agree. These are
  runtime file and transfer bills, not physical NAND counters or timing.

The fit improved both development suffixes without buying more traffic.
It did **not** meet the +1% quality margin even at the descriptive mean
versus Q4. Two histories cannot settle generalization, and no equal-memory
or speed comparison with the resident baseline was made. Do not pool
these targets with the earlier dense 64-window calibration result.
The next independent-domain screen is [specified separately](MISTRAL_DOCUMENT_RESERVE.md).

The [SHA-256 receipts](evidence/mistral-gate-history.sha256) are relative
to the WSL `deployment32-v1` directory. The compact audit is
`gate-scale-v1/history-v1/report/verified.json`; the manifest of raw
evidence is `gate-scale-v1/history-v1/receipts.sha256`. No weights,
per-token logits or documents are distributed in Git.
