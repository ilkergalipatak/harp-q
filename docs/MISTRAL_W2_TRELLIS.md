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
