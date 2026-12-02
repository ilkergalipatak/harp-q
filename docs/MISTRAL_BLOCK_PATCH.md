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

## Outcome: local prediction improved, language did not

On the 512 held-out positions per sentinel, patch/incumbent squared FFN error
was 1.242 / 0.965 / 0.975 / 0.840 at layers 0/10/21/31. The pooled ratio
was 0.861 (bias alone 0.936, no patch after dropping both leaves 1.020).
This was enough for the screen, not for a language claim. All four pages
reproduced byte-for-byte in the 32-layer fit. Calibration selected patches
in layers 2–31; layers 0 and 1 kept their deep leaves. Always applying the
patch in layer 1 gave 35.76× the incumbent local squared error. These are
on fixed teacher activations, not free-running perplexity.

| Full-model path | Development PPL | Second panel PPL |
|---|---:|---:|
| External llama.cpp Q4_K_M | 11.9734 | 13.3127 |
| W6/30 incumbent | 12.9241 | 14.0257 |
| Donor (remove the two deep leaves) | 13.0163 | 14.1168 |
| Always apply the rank-16 patch | 13.2785 | 14.7066 |
| Calibration-selected layers only | 12.9380 | 14.0033 |

Both panel controls reproduced the sealed incumbent compact arrays exactly.
The selected hybrid changed relative PPL vs incumbent by **+0.108% /
−0.160%** (paired one-sided 95% upper **+0.641% / +0.411%**, 29/64 and
31/64 window wins). Its upper gaps to external were +9.85% / +7.05%.
Neither the language improvement gate nor the +1% external gate passed.
Reject promotion. The affine patch is not part of live W6/30; do not give it
that worker's clocks. Equal planned optional bytes are not a measurement of
a live patch read. The local squared error screen was insufficient to predict
language quality; the hybrid does not establish that local fit caused the
loss. Hold publication/other-family validation closed.

Same GPU, stack and sealed sources as [the live report](MISTRAL_WIDE_LIVE.md).
Language: two pre-existing 64-window panels, batch 64, 64 positions, last 48
targets/window (3,072 per panel), causal FP32, no TF32 or KV; fresh 4 GiB
no-swap scopes, no original weights or external labels in model workers.
All-layer fitting sees only the calibration file; no parameters fitted on the
two scoring panels. Repeated development evaluations are not publication tests.
Next: screen changes to the **mandatory unselected W2 representation** on
calibration next-token loss as well as local distortion; keep the old path,
total bytes and packet ancestry as controls. Do not retune rank or exempt
additional layers using these two panels.

Reproduction: `patch-screen`, `patch-fit`, then `patch-score`, `patch-gate`,
`patch-hybrid`, `patch-hybrid-gate` in `scripts/run_seven_gains_wsl.sh`.
Last four take the SHA-256 of `patch-fit/result.json` as the fourth argument.
Use `audit_block_patch.py --pages` in the WSL study and
`audit_patch_language.py --hybrid` with the existing controls. Checkpoints:
`1c61314` (screen), `3e0cd2b` (all-layer language), `1d9104e` (hybrid).
Model-free Mac reanalysis reproduced decisions and paired bounds; three
floating-point entries differed only in the last displayed digit.
Digest ledger: [mistral-wide-live.sha256](evidence/mistral-wide-live.sha256).
