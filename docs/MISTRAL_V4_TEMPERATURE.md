# Can probability calibration close the Mistral V4 gap?

Protocol before fitting. The positive-scalar transformation of output logits
does not change greedy ranking, purchase decisions, weights, KV or packet
traffic. It may change sample probabilities. Do not infer a serving speedup.
Use the existing calibration panel A, identical 64 histories and the same
48 next-token targets per history for HARP and Q4_K_M. Re-run the original
full-model HARP layer-major quality oracle on the single WSL RTX 4090 GPU 0
to recover its full vocabulary (original compact records do not determine
non-unit-temperature likelihood). Bind the new output to the archived
top IDs, target logits, log normalizers and last-position vocabulary. Use
the two hash-pinned full Q4 control outputs already present. No new weights,
text, panel E, CPU/Mac timing, or retuning packet placement.

Independently select one inverse temperature per model from 0.75 through 1.25
in increments of 0.01. Minimize mean next-token NLL on A windows 0–31
only, tie to closest to 1 then smaller value. Freeze both scalars before
evaluating A windows 32–63. Report unscaled and calibrated PPL, top-1
accuracy, gap and paired 95% bounds resampling whole validation windows.
The intervals condition on the frozen fit. Report whether the calibrated
one-sided 95% upper relative PPL is at most +1% vs independently calibrated
Q4. Only a validation pass warrants full C replication. Also bound the
best *in-sample* scalar NLL by convexity in inverse temperature; an oracle
bound is diagnostic, never a deployable score. Report whether even this
optimistic correction could close the point gap. Otherwise shift effort
to the weight representation; do not tune on failed validation.

## Result: scaling does not remove the quality gap on A validation

WSL2, RTX 4090 GPU 0 only, Mistral-7B-v0.1, no downloads. New HARP
32-layer scores reproduced the historical compact output and purchases.
Both full Q4 parts were checked against their old hashes. Fit selected
inverse temperatures 0.99 (HARP) and 1.00 (Q4). Validation:

| Condition, same 1,536 targets | HARP PPL | Q4 PPL | Relative gap | One-sided 95% upper |
|---|---:|---:|---:|---:|
| Original | 12.0360 | 11.8167 | +1.856% | +4.162% |
| Independently calibrated | 12.0335 | 11.8167 | +1.835% | +4.149% |

HARP top-1 47.656%, Q4 48.242%, unchanged. Difference in paired
mean NLL gaps −0.000208, two-sided window bootstrap [−0.001141,
+0.000677]. Fail the +1% noninferiority gate; this is **not** proof of
population inferiority (the two-sided gap interval includes zero).
On these observed targets even the optimistic convex lower bound over
*all positive* HARP scalars vs the frozen Q4 score is **+1.808% PPL**:
the minimum is bracketed inside the grid and adjacent secants bound
what can be gained between sampled points. No C replication or change
to decoder temperature. Test weight encoding instead.

Reproduce on WSL with `run_conditional_up_wsl.sh temperature-screen ROOT D`,
then `v4_temperature_study.py prepare D PANEL_A REGRET_Q4 OUT fit`, then
`check` in the same OUT. Portable replay: `PYTHONPATH=src:scripts python
scripts/v4_temperature_study.py replay OUT check`. The private evidence
archive SHA-256 is `e20ff6bef18eefb504420302a58860c4026b781b01e4fcd6094160faae7ce580`.
It holds the per-window curves and two complete audit windows per model,
not the full weights. The WSL raw vocabulary remains private.
The [ledger](evidence/mistral-v4-temperature.sha256) and model-free window
witnesses replayed on Mac: only the last bit of one relative percentage
differed; PPL, intervals and decisions matched.
