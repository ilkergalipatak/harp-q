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
