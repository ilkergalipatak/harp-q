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
