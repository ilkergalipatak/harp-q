# Can the *same* W6 packets give better reconstructions?

Prospective development control after the failed selection/quota/last-block
gates. Preserve top-two W8 and six W6 experts and all existing packet bits.
Isolate one change: reconstruct each W6 magnitude bin from a fitted value
instead of the midpoint `4*b+1.5`. Two tables (input and output projection),
32 binary16 entries each = 128 bytes once per model, before a descriptor
and integrity hash. W2/W4 and full RTN8 remain unchanged. This optional
experimental interpretation requires an explicit version and table hash;
**never reinterpret an existing HQRG3201 model silently**.

Fit on the authenticated publisher BF16 expert tensors only, no activation
or language labels. Use the deployed group's rounded FP16 scale s and
RTN8 magnitude index, b=index//4. Minimize squared weight error in *weight*
units: centroid = sum(s*abs(w))/sum(s²), clipped to [4b,4b+3], rounded to
binary16. Absent bins use their original midpoint; all-zero groups have
zero weight in the fit. Separately fit even/odd expert IDs and evaluate
on the opposite parity at every layer. Report pre-BF16-cast squared error
vs midpoint; verify on both projection types and both directions. Only if
each drops >=1% seal the pooled two tables and open full development PPL.
Weight fit is shared with the checkpoint being quantized; this is not
cross-model or language generalization.

If admitted, decode actual authenticated W6 prefix bytes with the new
table and W8 with the original reader. Cross-check packed W6 weight bits
against an independent publisher-tensor calculation. Use both 64×64
development language panels; native dynamic W6/W8 is the unchanged
control. New routes may legitimately differ. For both panels require
the paired upper PPL ratio <1 vs old dynamic and <=1.01 vs full BF16
(same block bootstrap). No additional language data or table tuning.
A pass still requires a versioned descriptor, missing-suffix conformance,
physical selected-only execution and equal-quality external baselines;
no transfer/throughput claim from this screen. A failed gate closes this
two-table variant, not all possible progressive codecs.

## Weights passed; model quality partly passed

CPU calibration on WSL, no GPU, no language panel mounted in the fit
namespace. SHA-authenticated 1,536 publisher expert matrices (all
1,207,959,552 values). Opposite-parity weight SSE reduction (even/odd
test experts): input 4.911% / 4.915%, output 4.928% / 4.935%.
The frozen 128-byte table passed the threshold on all four cells.

Full development language test: WSL2/ext4, RTX 4090 GPU 0, driver 610.88,
deterministic BF16 PyTorch eager, batch one, 64×64 targets/panel, 6 GiB
host scope, zero swap. Both decoders used the actual authenticated packet
bodies; packed calibrated W6 matched the independent BF16-rounded weight
calculation **bit-for-bit for every weight**. The original W6 decoder
reproduced archived target losses, predictions and ordered routes exactly.
Both projections gave the fourth stage to exactly two of eight live
experts/position/layer. This **development** run materialized the banks
for numerical checks; it is not a live on-demand memory or speed result.

| Panel | Full BF16 PPL | Original W6/W8 | Centroid W6/W8 | Change vs original, point / upper 95% | Change vs full BF16, point / upper 95% |
|---|---:|---:|---:|---:|---:|
| A | 20.7721 | 20.8341 | 20.7131 | −0.581% / −0.332% | −0.284% / +0.163% |
| B | 21.9652 | 22.1495 | 22.0925 | −0.257% / +0.127% | +0.580% / +0.985% |

Absolute BF16 noninferiority passed on both development panels, including
B which previously missed (+1.139%). Improvement over the original
decoder was supported on A, **not** on B. Only 28/64 B windows had lower
mean NLL vs original (45/64 on A). Joint promotion gate **failed**.
No held-out expansion, production format change, or GPU speed claim.
Predicted IDs differed on 166/4,096 and 139/4,096 targets vs original.
Top-eight sets matched in 94.12% / 94.26% of layer/positions; top-two
sets in 97.38% / 97.32%. Same quota does not guarantee same cache traffic.

WSL `progressive-1/w6-centroid.ydg3zN/language-v1`; calibration `ec261c7`,
worker `6b29d1f`, auditor `b2c5f39`. Mac weight fit replay was byte-identical.
Raw language receipts replayed on Mac: every field, bound and decision
matched except B's displayed centroid PPL (one FP64 ULP). Replay
`scripts/audit_granite_centroid_language.py STUDY RECEIPTS_SHA`.
[Evidence hashes](evidence/granite-centroid.sha256).
