# Keep the refinement midpoint; refit the cheap W2 endpoint

Mistral-7B-v0.1, WSL2 RTX 4090 GPU 0, existing learned physical order,
W6/30, authenticated bank and calibration data only. No reserve, new
downloads, model family or serving default changes.

In B1-T each group of 128 uses two nonnegative FP16 magnitudes a,b, one
sign and one magnitude bit. T1 and its successors depend on the **midpoint**
of a,b, not their spread. Hold both code bits, all refinement bodies, W4
gates, W6 attention, exact down coordinates and the sum a+b fixed. Change
the spread separately per group; test half and full fitted movement, each
clipped to half of the old half-spread. Snap to a representable pair with
exactly the old FP64 sum (otherwise retain the original). No added runtime
coefficients or altered child endpoints. Changing a parent frame **does**
require rebinding hashes; numerical invariance alone does not authorize a
mixed old-child/new-parent bank.

Fit on the first 16 × 64 calibration inputs only, on the full internally
reachable teacher (W4 up, T8 down). Regress the unselected projection error
on the within-group signed spread directions in each output row. For up
use gated error and only the tokens not selecting this output group; for
down mask the selected input groups and exclude fixed BF16 exception
coordinates. Keep all cross-group terms in the ridge system (0.1 times
diagonal, per output). Fit and score different, isolated files.

Select between half and full by **next-token NLL**, not weight distortion,
on calibration rows 16–23, 48 suffix targets each. Tie goes to half.
Before inspecting the scoring panels, require improvement over unchanged
W6/30 both on those rows and on untouched calibration rows 24–31, with
at least 5/8 window wins in the latter. If it passes, blind-score the
selected arm on both existing 64-window development panels against the
reproduced incumbent and matched external Q4_K_M. Internal gate is paired
95% upper NLL <0 on both panels; external dev upper relative PPL ≤+1%.
If it fails calibration, do not consult either development panel to rescue it.
First validate the candidate FP16 words and emitted parent bytes, then, for
a passing candidate, rebind selected child ancestry and independently replay
real purchased extents before treating the new bank as deployable.
