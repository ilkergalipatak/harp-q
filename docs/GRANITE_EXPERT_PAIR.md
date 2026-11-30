# Can one demand read serve both projections of the same routed expert?

Offline feasibility, not a new quality panel, storage build or speed test.
Use the four already-qualified context32 extent workers (two waves for each
budget), all 16 requests, both prefill and 16 continuation positions. Exclude
the two warm-ups per worker. Keep rank policy, tier hits and byte bills fixed.

Proposed physical order per expert: input stage 0, output stage 0, input
stage 1, output stage 1, and so on. On disk miss W6/W8 needs one prefix;
on W6 residence an optional W8 refinement needs just the paired suffix.
No read is needed for a full file hit. Each component is already 4 KiB
aligned. This is a prospective *new derived layout*, not a reinterpretation
of the existing separate projection extents.

Require exact layer, selected expert ID, requested/actual depth and tier
agreement on both sides for every routed occurrence. Validate every file/H2D
bill from its original frame geometry; reconcile decode opens/reads and
file/H2D totals to the sealed physical qualification. If any mismatch occurs,
reject this uniform pairing rule. Report whole-request and decode-only call
counts, same bytes and maximum one-expert read. If retaining the current
all-inputs-before-outputs schedule, report the largest combined framed
output bytes deferred in a single layer. That's staging demand under one
implementation choice, not measured RSS or a proof of admission.

Only advance if both budgets save at least 25% of decode reads without extra
bytes or unselected experts. Next gate would be physical integrity/fallback,
memory and full score/route parity under both original caps. No throughput
claim until a separately counterbalanced physical comparison.
