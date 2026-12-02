# Can next-token loss tell us which Mistral residual packets to buy?

Protocol frozen before scoring. The previous same-size placement improved
held SwiGLU error 18.67% but barely moved PPL. Keep its exact HQZERO01 bank
and use language loss instead. This is a calibration experiment, not a
new quantizer, evaluation on C/E, or permission to change serving defaults.

- Use the existing WSL GPU 0 and WikiText training source only. Replay the
  prior exclusions through panel E, explicitly exclude the W4 activation
  fit/gate windows, then stratify 64 new windows with seed 620731. No shared
  12-token substring with the excluded windows. Even-index windows fit the
  ranking; odd-index windows test it. No newly downloaded text or weights.
- Score positions 16 through 62 inclusive (47 **observed** next tokens per
  window) of the 64 input IDs. Do not expose or score the unseen 65th ID.
  Keep inference FP32, TF32 off, 32 layers, each arm's own activations.
  For each layer individually, buy its entire 14 MiB of gate/up residual
  data with all other layers coarse. Measure gain as base NLL minus arm NLL.
  Single purchases are not assumed to add in a joint model.
- Freeze the top eight and bottom eight by mean fit gain, lower layer index
  first on ties. Compare the 32 fit and held layer means using Spearman rank
  correlation (average tied ranks); require rho >= 0.5. On the 32 held
  histories require that the mean singleton gain of the top eight beats the
  bottom eight in both halves, and the one-sided 95% lower bound is >0
  (10,000 paired whole-history resamples, seed 620732).
- If this passes, actually run the combined top-eight path against a
  fixed equispaced purchase (layers 0,4,...,28), the bottom eight, base
  and full. Buy at most 112 MiB of optional payload per 32-layer panel pass;
  measure file payload, not physical SSD or latency. Require lower held NLL
  vs stride and base in both halves and a one-sided upper below zero.
  Keep the original external +1% quality and downstream memory/latency gates.
  A static layer ranking, even if successful, is not an adaptive token router.

## Decision: the best and worst groups separate, but the full ordering does not transfer

The 64 new windows excluded 1,553 historical intervals. Replaying E before
sampling reproduced its existing seal. The scan propagated each branch's
own activations (base, full, 32 singletons) and evaluated 1,504 next-token
predictions per half. The fitter opened only the even-window losses and
sealed the layer lists before the odd-window analysis. Prior results, the
65th token, and other score files were not mounted for the GPU scorer.

- Frozen top eight: 31, 27, 6, 13, 23, 24, 16, 10. Bottom eight:
  29, 1, 5, 17, 25, 15, 11, 14 (zero-based).
- Averaged over individual purchases on held text, the top group improved
  NLL by 0.00539 nats/target vs base; the bottom group **increased** NLL
  by 0.00562. Their difference was +0.01100 nats, one-sided lower bound
  +0.00699, halves +0.00896 and +0.01305. This is **not** the gain from
  buying eight layers together.
- Fit/held Spearman rho **0.4073 < 0.50**. The conjunction failed. No
  combined eight-layer arm, adaptive placement, C/E, or latency comparison.
  The `joint/` directory contains only the independent decoder check.

### Is the current full endpoint strong enough?

After the rank decision, run the unchanged external llama.cpp Q4_K_M
as a **descriptive** endpoint check on the same 47 positions; do not fit
another allocation. Lower PPL is better. Resample the 32 whole held
histories, not 1,504 independent tokens.

| Unseen-to-the-ranker half | PPL | Relative to external Q4 | One-sided 95% upper |
|---|---:|---:|---:|
| External Q4_K_M | 13.35034 | — | — |
| HQZERO01, all gate/up residuals | 13.74265 | +2.939% | +4.495% |
| HQZERO01, no gate/up residuals | 15.04362 | +12.683% | +16.084% |

All residuals help on average but the all-paid endpoint still misses the
external +1% goal here. This is not proof that every intermediate
placement must do worse, or that these training-source histories represent
unseen publication data.

### Execution and independent checks

Windows/WSL2, guest ext4, RTX 4090 GPU 0, driver 610.88; Mistral-7B-v0.1;
PyTorch 2.7.1+cu126, eager deterministic FP32, TF32 off. The quality scan
was layer-major, 64 × 64 input IDs, no KV cache. The reader authenticated
and sent one packed layer at a time. This **multi-arm calibration scan**
read all parents and all children once; the 14 MiB charge is the individual
intervention's optional payload, not 32 independent physical SSD trials.
GPU scorer CUDA reserved peak 6,373,244,928 B; CPU reader and GPU worker
had separate 4 GiB no-swap scopes. No service timing or peak-budget claim.

A second GPU run rebuilt native Q4_K blocks from the actual parent/child
bytes, used the ggml C reference on the host for dequantization, and
independently computed FP64 log-normalizers on the host. For base, full,
and only layer 7, the worst difference over 192 per-window NLL means was
1.34e-15. Both readers' authenticated layer counts match the frozen
HQZERO01 plan. External raw llama.cpp output was separately rescored and
checked against its compact file on all 3,008 positions (window means
tolerance 1e-12).

### Exact-Q4 alternative: measured byte preflight, not a new quality result

The present bank makes one or both roles in some pairs permanently Q2_K.
Before another ranking experiment, check whether the **original** Q4_K
weights can instead be the recoverable endpoint for both roles. Reopened
the pinned native Q4_K_M GGUF and split and restored **all 7,168 real
projection stripes** byte for byte, with the 16 scale/min bytes and high
two bits in the parent. Actual gate/up payloads:

| All-Q4 split, gate/up only | Bytes |
|---|---:|
| Mandatory | 1,174,405,120 (1,120 MiB) |
| Available optional planes | 939,524,096 (896 MiB) |
| Full payload | 2,113,929,216 (2,016 MiB) |
| Previous all-paid payload cap | 1,673,527,296 (1,596 MiB) |

At the prior **payload read** cap, 476 MiB remain for exactly 1,904 of
3,584 paired children (256 KiB each, **53.125%**). Full disk payload
increases **420 MiB**. The preflight verified the prices are 4 KiB aligned;
it did not emit a new bank or price its catalog, infer quality at 53.125%,
or measure physical I/O. A future test must price index/manifest, restore
the complete Q4 control logits, then run actual selective reads under the
cap against strong fixed, equal-byte controls before any latency claim.

### Evidence

Private WSL experiment: `mistral-refinement-regret-v1/layer-value.WsQMth`.
`proof.tgz` SHA-256 `3f2dafbc664753941aa95b04bc55e06cd1f7158d52a3f48bbb7f49b2f05b66eb`.
The archive remains on WSL. The [file ledger](evidence/mistral-layer-purchase-rank.sha256)
binds the split, fit-only decision, per-history scores, read receipts,
independent controls, and price. Numeric scan/reader/replay entry points
are in `scripts/scan_layer_purchase.py`. The native Q4 worker is
`learned_gate_external.run` with the frozen panel input digest.
Where both the repository and extracted WSL proof are available,
`PYTHONPATH=src python scripts/audit_layer_purchase_rank.py EVIDENCE_DIR`
recomputes the decision. No score archive or model data were transferred
to the Mac; do not describe the real-panel audit as run there.
