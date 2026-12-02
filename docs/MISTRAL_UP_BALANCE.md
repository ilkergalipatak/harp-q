# Real-weight screen: input-channel balancing cannot advance in this form

Existing Mistral-7B-v0.1, WSL2 physical GPU 0 RTX 4090, 4 GiB no-swap
host cgroup. No new resources. Leave the on-disk and live paths alone.
This follows the [unpaid correction trial](MISTRAL_UNPAID_DISTILL.md).
Here we change the encoding of the W2 parent and re-encode the dependent
W4 child. Compensate the activation; no teacher-logit or target fitting.

For each input channel, compute RMS over the first 16 calibration windows
(1,024 positions of the unchanged stock graph). For each group of 64,
subtract its median log2 RMS, halve, round nearest-even and clip to
integers −2..2 (zero input RMS maps to 0). Let D be 2 to that power.
Encode W D using the stock V4 CUDA encoder and its W4 residual in the
same coordinates. Use x / D for this projection only. Store all 4,096
three-bit exponents as a 1,536-byte map in each mandatory up frame;
no uncharged descriptor read is needed to undo the scaling. This is a
private tagged study envelope; the released decoder does not accept it.

Measure 4 fixed physical stripes (0,28,56,84) and 8 disjoint stripes
(7,21,…,105) in **each** of 32 layers. Together: 201,326,592 up weights,
384 compensated stripe checks and 768 identity-encoded prefix checks.
For every sampled stripe require exact unquantized test dots before/after
compensation, byte-identical stock parent/child under the identity transform,
equality to the loaded stock GPU endpoints, independently decoded NumPy candidate
terms, verified SHA/CRC and a rebound child. Actual candidate frame bills:
37 parent pages, 35 child pages, unchanged for every sampled frame. 2,039
out of 131,072 layer/channel exponents were nonzero. No full bank built.

On the unchanged, actual carrier, record gate²-weighted squared **up
output error against the original weights**; W2 only on unpaid rows and
W4 only on paid rows, not simulated 50/50 exposure. Zero transforms
reproduced the archived stock score digest. Report pooled error ratio,
candidate/stock, lower is better:

|Held histories|4 stripes: W2 / W4|8 disjoint stripes: W2 / W4|
|---|---:|---:|
|First 8|0.9581 / 1.0825|0.9893 / 1.2869|
|Last 8|0.9516 / 1.0740|0.9785 / 1.3234|
|All 16|0.9550 / 1.0777|0.9842 / 1.3055|

Required ≤0.97 W2 and ≤1.01 W4 on both stripe panels and each held half.
**Reject:** modest and uneven unpaid improvement, substantial purchased
regression. This is a local mechanism screen on fixed hidden states,
not a language PPL or an I/O speed measurement. Do not build a full
bank, retune the exponents on held data, or open A/C/E for this candidate.

Next systems question: before adding a new codec, price *conditional
execution of cold FFN groups* against actual mandatory transfers. Use
only gate-derived decisions available before the up read. In an explicitly
approximate diagnostic, bound bytes that could truly be skipped under the
current layout; distinguish row-addressable up frames, down columns that
are not yet separate physical extents, optional traffic, H2D and actual
guest reads. Pair with a full-graph comparison to unchanged stock on
calibration, with zero-skip reproducing stock. Do not skip a required
ancestor, synthesize fictitious I/O savings, or change fallback semantics
on the live worker. Only implement a new layout if the bound is material
and actual model quality survives. This does not establish that dense
Mistral has the natural sparsity of an MoE model.

Reproduce with `bash scripts/run_conditional_up_wsl.sh balance-fit "$r" "$d"`
and `PYTHONPATH=src:scripts python scripts/audit_up_balance.py "$d/balance-fit" "$fresh_report"`.
[Ledger](evidence/mistral-up-balance.sha256); portable private archive
`5af6048c675c13891b79ddd698b5d818fa56946415b92c11121414e0ffa6933d`.
Mac audit matched the WSL report byte for byte. No model weights in Git.
