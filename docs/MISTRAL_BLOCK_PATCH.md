# Can a small functional residual buy back the unselected FFN error?

Calibration-only screen, registered before fitting. Do not tune on the
publication reserve or infer perplexity from this local error. Reuse the sealed
32 × 64 calibration inputs and existing compressed Mistral endpoints. On the
same full-refinement teacher history (W6 attention, W4 gate/up, T8 down),
compare each FFN on its own normalized input: (i) sealed 30/30/30/2,
(ii) 30/30/30/0, (iii) (ii) plus a calibration mean, (iv) (ii) plus a rank-16
affine map predicting teacher-minus-(ii). Routing is unmodified. The two saved
143,360-byte leaves pay for one aligned optional 286,720-byte correction.
Two FP16 factors of dimensions 4096×16 and 16×4096 and a 4096-element FP16
bias occupy 270,336 bytes before headers/padding. No original weights needed.

Freeze sentinel layers **0,10,21,31**. Fit on the first 24 calibration rows;
evaluate on the last eight only (512 withheld positions per sentinel). Center
both observations. Take the top 16 training output-residual PCs, fit their
coefficients using input-space ridge regression in dual form with ridge
0.1 × mean centered input squared norm. Include the intercept; round both
factors and intercept to FP16 before scoring. No rank/layer selection after
results. Compare sums of squared FFN output error to the reachable teacher;
require ≥5% pooled error reduction against (i) and improvements in ≥3 of 4
layers to advance to an all-layer blinded language test. Always report bias-only
and donor ablations. A hit funds a language test, not a deployment claim.

The four-sentinel screen passed (3/4, pooled −13.95% error) despite layer
0 worsening. For the subsequent language experiment freeze the same fit
on the same 24 rows at **all 32 layers including 0**. The four repeated
pages must be byte-identical. No exemptions, ridge/rank updates, or corpus
fitting. On both already-open 64-window scoring panels compare the incumbent,
donor without patch and all-layer patch on their own causal histories.
The incumbent compact predictions must replay exactly. Advance a new
deployment only if the patch beats both donor and incumbent on both panels
(paired 95% upper NLL <0) and separately report the +1% external development
Q4_K_M gate. Exact physical transfer and speed remain separate.

Before inspecting the full-panel language contrasts, the all-layer calibration
receipt showed a strong reversal in the earliest layers. Predeclare **one**
calibration-only deployment rule: choose the patch in a layer only when its
withheld sum of squared error is below the incumbent and it wins at least
six of eight withheld calibration windows; otherwise buy the two deep leaves
as before. No manual layer exclusions or threshold sweep. Keep exactly 92
leaves in either case. Reproduce the always-patch and incumbent arrays on both
panels before interpreting the hybrid. Require improvement over incumbent on
both (upper paired NLL <0); independently report the external +1% dev gate.
