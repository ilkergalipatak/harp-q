# Granite Q6_K: conventional quality control

Primary comparison fixed before conversion in [the native decoder gate](GRANITE_NATIVE.md):
unmodified llama.cpp b6000 Q6_K from the same sealed BF16 GGUF, no importance
matrix or tensor overrides. Use exactly the Q4 protocol: four blocks offloaded,
two CPU threads, fixed-ID full vocabulary plus both previous 64×64 development
target panels. Test both directions against HARP with a 1% margin on each
panel. Do not use these quality runs for latency; keep independent data closed.

## Diagnostic registered after primary quality, before collecting slices or full-GPU scores

The four-block run failed equivalence, with HARP's PPL lower on both panels.
Large fixed-history KL at the first position motivates a descriptive check;
it is not a basis for removing positions from the registered quality test.
Split the signed excess total NLL (Q6 minus HARP) into position 1 (64 targets)
and positions 2–64 (4,032 targets) per panel. Report the sum and per-target
mean of each, plus the first position's share of total excess. Never average
PPLs or replace the primary endpoint. Repeat the identical Q6 weights and
inputs in a separate roomy process with all 25 offloadable layers on GPU 0.
Compare individual targets, predictions, PPL and the two-sided decision to
the four-block scores. This is a placement sensitivity check, not an
alternative primary, a new dataset, or a speed comparison.

After the position/placement diagnostic and before reading policy slices:
apply the same position partition to dynamic HARP versus its **equal-byte
static** policy and versus W6. Both mixed arms use the identical shared
tensors, representation and exact two-expert upgrade quota. For positions
2–64 only, also report dynamic/control PPL and its paired one-sided 95%
upper bound, resampling the original four-window blocks, 5,000 draws and
seed 620414. Analyze each panel separately. These post-primary diagnostics
cannot promote the frozen policy or substitute for an independent panel.

## Results

RTX 4090 GPU 0, driver 610.88, WSL2/ext4, llama.cpp b6000 with the same
native scorer and CUDA libraries as the Q4 control. Q6_K: 169 Q6_K tensors
and 73 F32 tensors, 1,097,469,952 payload bytes. No new assets. These are
untimed quality runs (6 GiB no swap, context 128, one 64-token prefill per
window, 2 CPU threads), not 384/320 MiB admission or serving runs.

| Development PPL / primary four-block placement | A | B |
| --- | ---: | ---: |
| Native publisher BF16 | 20.7721 | 21.9652 |
| HARP dynamic top-two W8 | 20.8341 | 22.1495 |
| Standard Q6_K | 21.8280 | 22.7402 |
| HARP/Q6 one-sided 95% upper ratio | 0.96180 | 0.98360 |
| Q6/HARP one-sided 95% upper ratio | 1.05581 | 1.03643 |

The reverse bounds exceed 1.01 on both panels: **not equivalent**, no
quality-matched latency clock. HARP's point PPL was 4.55% / 2.60% lower.
Of the Q6-minus-HARP excess NLL, the first target (1/64 per window)
accounted for **87.75% / 109.71%**. On B, the other 63 targets slightly
favored Q6. All-GPU offload reproduced *every byte* of all 8,192 batched
target/prediction/loss records. It did not reproduce single-token decode:
13/14 argmax agreed between placements, max logit change 2.4361. Target
parity for prefill is not proof that all decode outputs are identical.

Even for HARP versus its own equal-byte static placement, first positions
accounted for **93.96% / 98.39%** of total NLL improvement. Over the other
4,032 targets/panel the dynamic/static PPL ratios were 0.99619 / 0.99912,
with paired upper bounds **1.00040 / 1.00475**. The corresponding bounds
versus all-W6 were 1.00235 / 1.00778. There is no reliable sustained
superiority on these suffixes. These are descriptive checks on development
data, not a change in the full-window metric or the native BF16 margin.
The expensive real demand path and its correctness still stand; quality
experiments here are numerical controls, not new SSD throughput results.

**Replay.** Archive `progressive-1/external-granite-v1/q6-quality-v1`;
[identity and result pins](evidence/granite-q6.sha256). The loader and
auditor retain Q4 defaults. Q6 conversion: `llama-quantize SOURCE OUT Q6_K 2`.
Use `granite_q4_control.py seal/score --recipe q6`, then repeat score
with `--layers 25` into a separate directory. From repo root:

```sh
export PYTHONPATH=src:scripts
python scripts/audit_granite_q4.py quality-q6 "$ROOT" "$RESULT_SHA" "$FIXED_SHA"
python scripts/audit_granite_q6_position.py "$ROOT"
python scripts/audit_granite_q6_position.py "$ROOT" --policies
```

Both audits of the positional checks reproduced byte-for-byte on Mac and
WSL. The primary report matched in all decisions, PPLs and intervals; five
auxiliary KL values differed by at most 4.45e-16 in floating-point replay
of the same SHA-verified score arrays. The old Q4 report still reproduces.
