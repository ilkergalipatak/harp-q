# Can two calibrated channel gains pay for a missing residual group?

Development experiment registered before fit. Reuse Mistral-7B-v0.1,
the [sealed learned bands](MISTRAL_LEARNED_BANDS.md), panels and GPU 0.
No new download or publication data. Retain the unmodified cheap router
and exact selected W4-up/T8-down endpoints. Compare 7 vs 8 bands/layer.

Fit on 32 × 64 calibration inputs only, traversing the fully refined
quantized graph (teacher = the reachable endpoint, not BF16). For each
layer use the W4 gate and G2 up to select seven coactive groups. On
**unselected** activations fit one up gain per channel, least-squares
to gated W4 up with ridge 0.1 toward one. On these gain-adjusted
inputs fit one down-column gain by matrix-free preconditioned conjugate
gradient (six iterations) to match the T8 high-endpoint projected
unselected activations; same diagonal ridge. Clamp to [0.5,2] and
round to FP16 **before use**, including when fitting down. Zeros keep
unit gain. No labels, panel-specific adjustments or retuning.

Controls: repeated old eight; plain seven; explicitly stored identity
gains at seven; up only, down only (the same fitted tables as joint),
both at seven. Each arm evaluates its own causal history. Score both
64-window panels vs their own frozen llama.cpp Q4. Primary internal
gate: joint seven beats both plain seven and incumbent eight on **both**
panels (one-sided 95% paired NLL upper <0). External dev upper relative
PPL ≤+1%; 4 GiB warm guest read ≤430,000,000 B. Trace actual selected
extents and keep the full model oracle, physical FFN witness and
storage-only time distinct. Do not assume scalar corrections buy accuracy.
