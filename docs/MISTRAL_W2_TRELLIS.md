# Two-state W2 parent: fixed-rate real-weight screen

Registered after the privileged-router screen and before fitting or scoring
this codec. Only WSL GPU 0 and the two existing SHA-256-bound BF16 shards.
No language data in conversion. Same 128×128 tiles, same FP16 scale per
64 weights and one byte per four weights. Start state zero for each scale
group. State zero uses the existing 256×4 Gaussian dictionary; state one
uses the same dictionary multiplied by the fixed normalized 4×4 Sylvester
Hadamard, rounded to FP16. The low bit of each byte is the next state.
At fixed scale choose the minimum squared-error path by two-state Viterbi;
alternate with the existing two rounded-scale least-squares steps. Only
change W2. Re-encode all subsequent residuals relative to that parent
with the original independent V4 code. Do not reuse a previous child's
ancestry, modify released files, or claim trellis coding as a new invention.

Compare original V4 with this one candidate on the pre-existing eight
tile coordinates per matrix, all 32 layers, both FFN roles (512 tiles).
Exclude the same exact down exceptions in both SSEs. Check rate at every
available prefix and independent CPU decode of the GPU bytes. Screen
passes only if W2 pooled SSE falls ≥2% in **both** roles, W2 improves in
at least 24/32 layers per role, and no pooled available upper-prefix SSE
rises >2%. This is a codec screen, not a language or I/O result.
If it passes, bind the codec separately and build a new bank for a matched
full-model language calibration; if it fails, do not build or deploy it.

### Full-model gate registered after the weight screen, before bank conversion

Weight gate passed (512 tiles, 32/32 favorable W2 layers in both roles).
Build separate immutable `HQTCBANK1` with an `HQTCBK01` descriptor;
same physical prices and W6 attention/W4 gate/exact down exceptions.
Use the cheap (20;60,12,0) split route *unchanged*, not privileged
information. Calibration A compares against the bit-reproduced stock
coarse split and matched external Q4 from the router diagnostic.
Require ≥1% lower PPL, both halves lower and one-sided paired 95% upper
NLL <0 vs the coarse split for a fresh-panel replication. Record external
upper relative PPL (target ≤+1%) separately; no publication/family opening
on calibration alone.

Freeze train-only panel E (seed 620517, disjoint from A/B/C/D and
their historical exclusions) before A scores. Do not score E unless
A passes the internal gate. Replicate the unchanged cheap router at
identical price against V4 and matched Q4_K_M, same thresholds as above.
