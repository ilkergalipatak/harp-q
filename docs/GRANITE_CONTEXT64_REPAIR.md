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
