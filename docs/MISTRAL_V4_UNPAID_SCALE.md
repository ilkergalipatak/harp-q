# Can the *existing* W2 scales preserve unpaid up outputs better?

Mechanism preflight, registered after the privileged role diagnostic,
before fitting scales. Do not touch A/C/E scores. Use only the old,
disjoint 32×64 fit histories; first 16 whole windows for fitting, last
16 for evaluation in two eight-window halves. On the actual quantized
carrier, target BF16 up dot products only where a 128-channel group
is **not** in the current top-20 up purchase. Weight squared output
error by this output channel's squared SiLU gate. Original files and
KV are not changed; this is an offline fit, not a serving run.

Fixed sentinels: layers 0/8/16/24, physical output groups
0/16/32/48/64/80/96/111, row 7 in each. For each of the 32 rows keep all
4,096 W2 indices/weights' vector assignments fixed (one index per four
weights); fit only the 64 existing FP16 scales. Regress target error
on each scale group's original dot contribution. Ridge 0.1 times each
weighted feature's squared norm; bound multiplicative changes to ±12.5%
before FP16 rounding, zero original groups stay zero. No tuning of the
ridge, clipping or row set on the validation windows.

Gate for *building* a full candidate, not a PPL gate: average of the four
per-layer held-out weighted SSE ratios ≤0.99, improvement in ≥3/4 layers
and both eight-window halves improve on mean layer ratio. Require original
byte count, independent feature/dot checks and unchanged baseline logits.
Report train/validation and all layer ratios even if this fails. If it
passes, a full candidate still needs new authenticated W2 parents **and**
corresponding W4 children (prefer restoring the old paid W4 endpoint,
not BF16); only actual full-model NLL/traffic/latency can promote it.

Descriptive check fixed before looking at any fitted errors: refit an
unconstrained continuous scale vector *on* each row's validation positions
using least squares, and report its in-sample SSE floor. This uses validation
targets and is **not** an admissible fit or an alternative progression gate.

## Result: the local mechanism clears the build gate

WSL GPU 0 (single RTX 4090), distinct 4 GiB zero-swap scope. On the
four equally weighted layers, train ratio 0.70295; held-out halves
0.95074 and 0.93047; all held-out 0.94145 (**5.85% lower weighted SSE**).
Layer 0/8/16/24 held-out ratios 0.87240/0.96676/0.97462/0.95203.
18/32 rows improved strictly; unpaid validation exposure ranged 0–1,023
of 1,024 positions per row. A zero-exposure row provides no evidence
about that row. 1,916/2,048 existing scale fields changed. The optimistic
validation-fit floor ratio was 0.59447, not an achievable held-out result.
No candidate token scores or clocks were measured here. Both audits
reconstructed ordinary W2 dots from the original codewords, the scaler fit
kept the same field widths and the unchanged model reproduced historical logits.

Reproduce with `run_conditional_up_wsl.sh unpaid-scale-fit ROOT D` then
`PYTHONPATH=src:scripts python scripts/audit_unpaid_scale.py D/unpaid-scale-fit`.
[Ledger](evidence/mistral-v4-unpaid-scale.sha256); private archive SHA-256
`8f0e1618f7ba89f203b6dc6f5ad01f231eba37e5aa36271d8ba7dde59ad59ba8`.
Independent Mac replay matched the build decision, counts and ratios to rounding.
