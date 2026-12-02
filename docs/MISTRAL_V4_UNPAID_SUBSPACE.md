# Can an eight-dimensional input subspace repair *unpaid* up outputs?

Mechanism screen registered before collecting data. No A/C/E labels, new
histories or live change. Fit PCA on the first 16 of the existing 32 disjoint
calibration histories (all 64 positions). For each layer take the top eight
uncentered right singular vectors of actual quantized-carrier inputs X in
FP64; pin signs, round basis B to FP16. Compute C = (BF16 − W2) B in FP64,
round C to FP16. Do not estimate a whole FFN teacher or change paid W4.
Measure on the unmodified carrier, applying just (x B) Cᵀ on each channel
where its physical 128-row group was not purchased. Weight squared up error
by that channel's actual SiLU². Report all 32 layers, in-sample and held-out.
No A-based ranking of PCA dimension, hyperparameters or training subsets.

Decision to build any serialized format: equal-layer mean held-out SSE ratio
≤0.90 overall **and** in each eight-window half, at least 24/32 layers better.
Even a pass is not a PPL or timing result. Budget feasibility only: one
FP16 128×8 coefficient block per mandatory up stripe, 64×8 FP16 input-basis
pieces in the first 64 stripes. Charge all 294,912 useful B/layer (9 MiB
across 32 layers); max 3,072 extra B per stripe vs 3,944 currently unused
aligned bytes. Do not reinterpret V4 zero padding. A future format would
need a distinct tag, authenticated bodies, rebound W4 and fallback checks;
extra device bytes, computation, H2D and clocks would still need measurement.

## Result: improvement in every layer, but not both required margins

WSL2, RTX 4090 GPU 0 only, Mistral-7B-v0.1, distinct 4 GiB zero-swap
scope. Training ratio 0.80293; held-out ratio 0.89663, 32/32 layers
improved. Held-out halves **0.90342 and 0.88941**: the first exceeded
0.90, so no frame change and no full language run. This was 1,024 held-out
positions, not 1,024 independent documents. Filed numeric red/green tests,
window energy identities, 32 eigenvector residuals and independently checked
probe dots. The unchanged fit-panel logits matched the archived control.
WSL phase `unpaid-subspace-fit`; replay with
`scripts/audit_unpaid_subspace.py D/unpaid-subspace-fit/result.json`.
Mac regenerated the exact WSL report. [Ledger](evidence/mistral-v4-unpaid-subspace.sha256);
private archive SHA-256 `6fd35ad141264c579f90aa3284c4c51ef18e4c4d4c080b01f2acf6a20eb01206`.
