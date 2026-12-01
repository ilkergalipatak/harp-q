# Does the first page exchange cause the second on Shakespeare 64?

This is a retrospective causal diagnostic, **not a new selector**, timing
trial, holdout or repair to the [failed primary gate](MISTRAL_MC1_STATIC_CONTROL.md).
Freeze this contrast before observing the new trajectories:

- Original Mistral MC1, RTX 4090 GPU 0 on WSL2/ext4, 2 GiB hard host cap,
  swap zero, same GPU allocator cap and one bundle. Only the registered
  16 input IDs from Shakespeare row 64 are visible; let the next four
  emissions run freely (stop at EOS). No full-model load or new weights.
- Run two fresh physical workers. Both compute the natural 59-band order,
  check its SHA-256 at position 8, layer 20 (zero-based), make the same
  temporary identifier round-trip, and keep the natural witness. Sham
  keeps band 81 at rank 59. Exchange substitutes 172 **only at that rank**.
  Neither arm reads a reference score, gate vector or downstream choice.
- Check the sham against the original uninjected physical scores, all
  ordered page choices, capture arrays, scope and logical I/O. For the
  exchange require identical upstream evidence, the one changed applied
  rank, and independent reconstruction of the live selected-read counts
  and byte bills. Crossing the quota or failing these controls invalidates
  interpretation. No timing inference from instrumented workers.
- Primary outcome: does the **naturally** selected set at position 8,
  layer 21 match the as-issued dense set (398 rather than 75)? Report
  the ordered comparison separately. Disclose gate RMS and the signed
  398−75 energy margin in all arms. Report remaining distinct set/rank
  discrepancies over the shared causal history, four-token trajectory,
  max score error and the first 16 true document-target loss differences.
  Local recovery is not evidence of corpus quality or general stability.

## Result: restoring 172 restored the next natural selection

Both workers finished on WSL2 GPU 0 (RTX 4090, driver 610.88, torch
2.7.1+cu126, ext4, eight threads; 16 inputs, batch one, four generated,
no warm-up or timing). The sham exactly reproduced the previously
sealed natural scores, ranked pages, four captures and logical bills.
At layer 20 the treatment's **incoming** gate, energy and natural rank
were bit-identical to sham. Only the applied final 8-page band changed.

| Position 8, layer 21 and downstream history | Sham (81) | Exchange (172) |
|---|---:|---:|
| Natural band at the 59th rank | 75 | 398 (issued dense: 398) |
| Energy(398) minus energy(75) | −0.003333452 | +0.001398679 (dense +0.001399288) |
| Gate RMS difference vs issued dense | 0.000597770 | 0.0000002464 |
| Ordered disagreements / 608 layer-positions | 19 | 0 |
| Actual set disagreements / 608 | 2 | 0 |
| Maximum absolute logit error | 0.02207565 | 0.00043726 |
| Maximum absolute true-target NLL difference (first 16) | 0.00069413 | 0.00001243 |

Both emitted `[28804, 13, 13, 28737]`. File/H2D bytes and extent counts
were identical, although the requested addresses were not: prefill
5,902,041,088 / 5,788,270,592 B, 19,996 reads; next positions each
3,475,251,200 / 3,803,717,632 B, with 1,299 / 1,200 / 1,207 reads.
Both reserved 1,717,567,488 B in PyTorch. The actively substituted
decision counts in the 608; all **607 other sites were free**. This
establishes that this single local exchange was sufficient to restore
the downstream selection on this request. It does not locate the first
upstream floating-point perturbation or give an online rule for knowing
which band to select. Leave the eight-prompt primary result at 3/8.

WSL child: `quarters-v1/layer20-intervention-v1`. Reproduce with
`launch_qcompact.py down-free4` and the original quarter-probe arguments
plus `--mc1-layer20`. The portable audit is
`scripts/audit_mc1_layer20_intervention.py WORK CUTOFF_PROBE MIDROOT
PLAY_PANEL_NPY RECEIPTS_SHA`. Its report matched byte-for-byte on Mac
and WSL. [Artifact fingerprints](evidence/mistral-mc1-quarter.sha256).
