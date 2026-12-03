# Physical low-window demand witness

Registered after the paid-policy pass, before reviewing held error results.
Use the first held BF16 position (index 1,024) of every one of the 32
archived layer-input tensors. This is a width-one teacher-input operator
replay, **not** a causal whole-model request. Use the existing native
4096-byte-aligned banks and O_DIRECT, the same lane catalog and independent
group pins. No GGUF or unchosen child read in the demand worker. Per
layer keep its fourteen paid parent ranges (and fourteen paid middles on
even layers) only until the current choice is known. Score the real
width-one products, buy the seven highest groups, immediately compute
the refined products, then drop the temporary layer buffers. No
inter-layer weight cache or active KV offload. The tactic pays nonzero
decision workspace; this witness is not proof of an end-to-end memory win.

Require agreement with all batched choices at that position. Capture
the actual group/stage order; reconstruct it against the mask outside
the demand worker. Independently compare each low energy and each acquired
product change with the separate policy/oracle GPU passes, relative
tolerance 0.001 (absolute floor 1e-12) for batch-one versus batched FP32
matmul. Demand must never read their score/error/choice files or any
targets; they are opened only by the offline auditor. Report stage-level
counts and actual native aligned bytes separately from the earlier
compressed price. Passing is a mechanism demonstration even if the
learned static control wins on error; not grounds for a clock.

## Result

All 448 width-one decisions matched the sealed batched witness. The
O_DIRECT trace comprised **448 base, 336 middle and 112 terminal reads**,
in dependency order: **1,658,847,232 actual native bytes**. Exactly 112
odd middles and 112 even terminals were bought after the corresponding
layer was scored; the other 224 optional ranges were not read. Maximum
relative discrepancy vs separate passes: 1.47e−6 for paid energy and
4.67e−5 for product change on acquired groups. The layer-local paid
frames plus low products took at most 52,355,072 B; measured peak of
allocated device tensors was 199,963,648 B for this operator replay,
not full-model VRAM. This is the raw-stage source, not a measurement of
the compressed transport's runtime.

Export the ledger-pinned `POLICY_PIN`, `ERROR_PIN`, `DEMAND_PIN` at the
[original WSL leaf](MISTRAL_MIDDLE_PURCHASE.md);
`"$py" witness_middle_demand.py audit | cmp - demand-verified.json`.
Only the auditor opens the separate saved scores, choices and errors.
