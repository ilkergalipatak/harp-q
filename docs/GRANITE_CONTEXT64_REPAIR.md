# Granite attention-product repair: frozen before independent testing

This is a model-free arithmetic admission, not decoder admission or timing.
Environment, shapes, cancellation stress, isolated workers, budgets and
the exact-word policy are unchanged from [the failed screen](GRANITE_CONTEXT64_ADMISSION.md).
By fitting only its seed 620452 to candidate scalar reductions we found:

- QK: keep existing rules through 44 keys and at multiples of eight. Above
  44 at other widths, use eight contiguous groups of eight, half-tree merge.
- AV: at 33–64 keys reduce sixteen contiguous groups of four; missing
  entries contribute zero and the merge is again a half-tree.
- Do not change the computation at 1–32 keys, including the 24-key WMMA path.

Freeze this rule before generating the new seed **620453**. Run newly built
workers at 224/288 and 384/320 MiB host/device on both original and independent
panels. Require identical respective binaries, a replay of the old operand
and reference identities, distinct fresh operands and reference, and exact
CUDA-reference bytes in every arm. Recheck the sealed original 1–32 positive
control under both budgets. Any mismatch blocks advancement. A pass says
nothing yet about longer softmax, RoPE, whole-model routing, quality or speed.

## Result: product admission passed

RTX 4090 GPU 0, driver 610.88, WSL2, CUDA 12.9/SM89, G++12,
PyTorch 2.7.1+cu126. Old failures: 19,515 QK + 31,521 AV bit differences.
After the frozen change:

| Input | Words per budget | Different at tight / wide |
|---|---:|---:|
| Original 32–64, seed 620452 | 473,088 | 0 / 0 |
| Independent 32–64, seed 620453 | 473,088 | 0 / 0 |
| Original 1–32, including 24-key tensor-core control | 362,464 | 0 / 0 |

All six isolated workers ran without swap/OOM. On the long panels tight
host peaks were 104,718,336–105,066,496 B; wide 104,136,704–104,333,312 B.
Tracked GPU peaks were 293,367,920 / 324,038,768 B, including artificial
resident ballast, not a live decoder. The two budgets used their respective
unchanged executables across all three panels. A second GPU generation
of the independent panel reproduced both file digests. This identifies a
matching arithmetic order on these shapes and this software stack, not
vendor internals.

Registration `af88683`, worker `b5be423`, auditor `50785af`. Retained WSL
`context32-v1/attention64-repair-v1`. Replay with
`PYTHONPATH=src:scripts python scripts/audit_granite_late_repair.py STUDY`
(Mac replay accepts `--portable` and reproduced WSL JSON byte-for-byte).
[Checksums](evidence/granite-attention64-repair.sha256).
Next independent gate: [composed causal attention](GRANITE_CAUSAL64.md).
