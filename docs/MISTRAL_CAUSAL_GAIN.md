# Four FFN amplitudes fitted against *language* loss

Registered after the failed BF16-FFN regression, before fitting or seeing
the causal gain scores. Not another local SSE fit and not fine-tuning on
A. Retain the funded V4 (20;60,11,0) route and all its original weights.
Apply a scalar to the actual FFN contribution **before the residual add**;
do not rescale attention or the skip connection. Tie one scalar across
each consecutive block of eight layers. No intervention at identity.

On the existing disjoint 32-window fit histories score unit gains, then
nine arms in total including ±1/16 on each of the four blocks separately.
Use 48 suffix targets per history outside the blind workers. For each
block choose the lower mean NLL direction, ties retain identity, and
enable it only when both half differences vs identity are negative and
the paired mean difference plus one sample standard error is negative.
Use the resulting four values together exactly once on A if nonempty.
No coordinate iterations, block exceptions or other amplitudes on A.
If empty, stop. The symmetric probes let us report both directions.

Account for one authenticated 4KiB optional descriptor containing all
four coefficients; even charging a full uncached read at each of 32
layers stays below the incumbent logical budget. If missing or invalid,
use 1 at every block; do not change the quotas. Compare fixed map to
same-funded identity, original 12-deep V4, and external Q4_K_M. Require
≥1% lower PPL vs V4, two lower halves and paired 95% upper NLL <0;
also require same-funded upper NLL <0. External +1% upper PPL margin
separate. A is reused, not publication evidence. No speed or measured
I/O claims. A passing internal candidate needs independent, newly sealed
development histories and physical replay before promotion. E remains closed.

## Result: the rule retained identity in all four blocks

All nine blind fit outputs were checked on 1,536 suffix targets; unit
logits matched the earlier funded fit byte-for-byte. The closest probe
was +1/16 in layers 8–15: mean ΔNLL −0.001728, SE 0.001838 (half means
−0.001289, −0.002167). It did not clear the frozen criterion. All other
probes had positive pooled ΔNLL. Steps [0,0,0,0]. No candidate descriptor
was emitted, no A run was opened for this family, no threshold changed.
This does not rule out all end-to-end quantization calibration.
