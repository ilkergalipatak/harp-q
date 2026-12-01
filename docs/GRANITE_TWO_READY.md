# Can two ready Granite-MoE requests actually share expert packets?

Offline screening while the dense Mistral qualification runs; no new
prompts, model, GPU workload or speed claim. Use the certified, pinned
Granite clock qualification: the original sixteen independent requests,
two waves, first registered order. Pair adjacent scored requests within
each wave, never warm-ups, never optimize partners by route. Compare the
16 already-emitted continuation positions at equal step, same layer only.
Count overlap in top-eight and top-two experts. For a shared expert,
count its W6 file base only when both single-request traces read it,
and its W8 refinement only when both requested top-two precision.
For H2D count base when both transferred it. Reconcile each original
bill, each rank and trace SHA before reporting.

This computes potential duplicate traffic removed by sharing identical
stage payloads, **holding original prior residency fixed**. It does not
simulate a new warm-cache state, grant free GPU memory, or permit loading
an unselected expert. A real two-request MoE test is worth prioritizing
for traffic if this accounts for at least 10% of original expert file
and H2D bytes at both budgets. No extrapolation to all model bytes.
