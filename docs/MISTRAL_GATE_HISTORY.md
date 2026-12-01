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
