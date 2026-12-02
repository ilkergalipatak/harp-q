# Mistral: can activation weighting buy quality at the Q2_K up price?

Protocol fixed before encoding/scoring. Fit only on the previously recorded
HARP up-input Gram matrices (32 fit histories, no labels). Evaluate on the
separate development panel A: 64 histories, suffix positions 16–63, 3,072
teacher-forced predictions. A is not an untouched publication test.

Use the original Mistral F16 GGUF, b6000 quantizer and identical Q4_K_M
settings except for the Q2_K up override. Compare no importance matrix
(historical encoding, freshly scored on A), **all-ones** importance, and the
diagonal of the existing shrunk/normalized 4-channel activation Gram blocks.
The all-ones control matters: in this llama.cpp version even a constant
importance matrix selects a different Q2_K optimizer. Use one 4,096-entry
vector per up projection and discard it after packing. No scores or labels
may affect the vectors. Require all 32 up payload sizes unchanged, shapes
unchanged, and all other 259 tensors identical. Check both input disjointness
and the external Q4 score files before comparing.

Report PPL, paired relative PPL and one-sided 95% bootstrap upper bounds
(10,000 whole-window resamples, seed 620476), halves and top-1 agreement.
Credit activation weighting only if its upper bound is below zero vs **both**
flat and no matrix and both halves improve in both comparisons. Promotion
additionally requires both halves and upper bound at most +1% vs full
external Q4_K_M on A. These are conjunctive, directional development gates.
Do not change thresholds or use C/E on a miss. Even a pass is only a native
quality control: a progressive equal-budget HARP representation, actual JIT
I/O and end-to-end latency must still be tested separately.

### Follow-up registered after the importance results, before role-swap scoring

Separate hypothesis on the same development A: instead of compressing up,
compress **gate** to flat-importance Q2_K and leave up at conventional Q4_K.
Both roles have the same shape. Use the same 32 all-ones vectors and
quantization optimizer; only the tensor names change. Require identical
total GGUF bytes to flat-up, 64 swapped payloads, all 227 other payloads
unchanged; on each layer check that the restored Q4 up is byte-identical
to external Q4. Run the same isolated full-model worker with fixed external
logits. To consider HARP integration require gate-Q2 better in both halves
and upper <0 vs flat-up, and both halves and upper ≤+1% vs external Q4.
Do not interpret this follow-up as independent confirmation of prior results.

After the static swap comparison, and before reading prefix losses, fix
one exploratory selector: from the two flat-importance arms choose the
one with lower NLL over positions 0–15 (ties: flat-up). Target at position
15 is input token 16, already available before predicting target 17.
Keep that choice for all suffix positions 16–63 of the history. Contrast
with always flat-up and external Q4; also report the unattainable hindsight
minimum of the two *whole-suffix* means. No tuning, no C/E or promotion:
prefilling both encodings, keeping KV and any extra reads are not free.

## Outcome of the importance experiment

Mistral-7B-v0.1, WSL2 ext4 VHD, physical RTX 4090 GPU 0, driver 610.88,
llama.cpp b6000. Each arm: its own 4 GiB host scope, zero swap, verified
idle admission, 33/33 GPU layers, positions in two batches of 32 histories,
configured context 256 and batch/microbatch 128. Every fresh external Q4
FP32 logit exactly reproduced the independent archived control. Fit and
A share a corpus but not a 65-token window: closest starts 221 tokens apart.
No new corpus, checkpoints or private source deployment.

| Native full-model control on A | PPL ↓ | vs Q4 | One-sided upper | Top-1 correct / 3,072 |
|---|---:|---:|---:|---:|
| External Q4_K_M | 11.68322 | — | — | 1,481 |
| Q2 up, no importance | 12.05545 | +3.186% | +4.432% | 1,439 |
| Q2 up, all ones | 11.93445 | +2.150% | +3.253% | 1,469 |
| Q2 up, fitted diagonal | 11.95349 | +2.313% | +3.387% | 1,455 |

**No demonstrated activation-specific gain.** Diagonal vs flat: +0.160%
(upper +0.935%), halves −0.320% / +0.641%, 31/64 windows improved.
Diagonal vs no matrix: −0.846% (upper +0.332%), halves −1.724% / +0.040%.
Flat vs no matrix improved the point estimate 1.004%, but upper +0.008%
still includes no gain. Do not attribute this point difference to activations.
The full model files for flat and diagonal are **exactly** 3,928,037,664 B.
All 291 shapes and the 259 non-up payloads match Q4 bit for bit. All 32
up payloads are 19,267,584 B for each Q2 arm. Compared with no matrix the two
calibrated files add only 96 header bytes (provenance, not runtime weights).
These controls do not measure request latency, RAM–GPU traffic or SSD reads.

## Outcome of the equal-byte role swap and prefix diagnostic

Verified metadata and complete file size identical to flat-up; 32 gate
tensors swapped Q4→Q2, 32 up tensors restored Q2→original Q4, the other
227 payloads unchanged. Fresh gate-Q2 PPL **12.04839** vs 11.93445
flat-up: +0.955%, upper +2.333%, halves +1.625% / +0.289%. Gate-Q2
won 34/64 windows, but the losses on the remaining windows outweighed
those wins. Vs external Q4: +3.126%, upper +4.310%. Neither role wins
the deployment gate. In the [earlier byte bound](MISTRAL_UP_BUDGET_GATE.md)
the hypothetical HARP down/attention plan with Q2_K gate and full Q4_K up
would free 411,156,480 gate bytes against the stock representation, leaving
only 20,034,901 B slack on the tightest history. This is a necessary byte
check, not a measurement of such a hybrid's quality, reads or latency.

The early-loss selector chose gate-Q2 on 16/64 histories; it picked the
better suffix arm on only 26/64 overall. PPL 12.00870, **0.622% worse**
than always flat-up (upper +1.321%). Even the optimistic, label-informed
best whole-history choice gives PPL 11.69459, +0.097% vs Q4 but upper
**+1.069%**: even that diagnostic misses the fixed upper margin on A.
It is not an implementable Q4-quality serving result. This lower envelope
applies only to these two whole-graph choices on these same windows, not
to within-layer precision assignment.

**Decision:** no C/E, no new family and no live timing for these whole-role
variants. The next HARP question is narrower and testable: which side of
a *matched 128-row gate/up pair* deserves the higher precision under an
unchanged serialized bill? Fit a fixed choice on separate activations by
error in the actual product SiLU(gate) × up, then freeze it before full-model
evaluation. Charge the map, base, aligned residual and touched bytes; nominal
bits alone are not a budget. No target-assisted online oracle.

### Reproduction

Reuse the [previous Q2 preflight](MISTRAL_UP_BUDGET_GATE.md) F16 source,
quantizer and vendor libraries. For each tensor use legacy imatrix fields
name, ncall=1, nval=4096, 4096 little-endian FP32s; 32 entries. Diagonal
is the flattening, in logical input-channel order, of the already
normalized and 10%-shrunk 1024 × 4 × 4 block [Gram](MISTRAL_V4_GRAM_UP.md).
From an arm-specific directory with the identical input basename:

```sh
llama-quantize --imatrix importance.dat --include-weights ffn_up \
  --tensor-type ffn_up=q2_k mistral-f16.gguf model.gguf Q4_K_M 8
```

Use `ffn_gate` in both flags and in the 32 entry names for the separate
gate arm. Forward only the sealed inputs to `control model.gguf 33 quality64`.
Verify each 262,144,000-byte logit file, then use the separate label panel.
Private WSL directory: `mistral-refinement-regret-v1/up-iq-study.iDKIUY`.
[Model-free scores, raw logits/model SHA-256 and scopes](evidence/mistral-up-importance.json).
[Gate swap receipt](evidence/mistral-q2-role-swap.json) and
[observed-prefix losses](evidence/mistral-q2-role-prefix.json) bind the follow-ups.
Run `PYTHONPATH=src python scripts/audit_up_importance.py build` to recompute
window statistics, compare them to independent full-logit reductions, and
check the archived Q4 endpoint. Do not commit the GGUF files or raw scores.
