# Can the request's own prompt choose its retained expert packets?

Trace-only prospective screen. The [64-position qualifications](GRANITE_FULL64_AHEAD.md)
supply two disjoint scored rosters of eight real requests (ignore the two
warmups per roster); this is not a holdout language test. No GPU work,
new prompts or weights. Use the repaired serial workers' ordered routes
and physical per-step paired reads and guest expert file/H2D bytes.

Both policies start with the existing dedicated B-frequency GPU/RAM slots,
empty at request start: 1/2 or 2/4 W6 experts per layer. Run identical
prefill for positions 0–15. At that boundary alone, count each of the
eight already-selected expert IDs once per layer and position; sort by
decreasing count, breaking ties by the frozen B-frequency rank. Assign
exactly the same numbers of slots in that order, then freeze for all 48
following positions. Keep an already-filled slot only when its expert and
tier remain unchanged. Drop the others before admission; no free tier
move, speculative read or preload. On first demand pay the full actual
W6/W8 bill, retain only W6, and always pay the top-two W8 suffix. Do not
use future tokens, cross-request state, an extra arena or W8 retention.

First reproduce the actual fixed-placement bill at **every position** of
every request, cap and roster. Price the candidate only on those same
routes. Report decode-only paired calls, file bytes, H2D bytes per request,
aggregate savings and strict file wins, separately by roster and budget.
Also show an unattainable optimistic fixed-placement lower bound on file
and H2D: at position 16 give every eligible slot a free full W6 prefix and
choose its occupants by the *future* 48 positions. This bound applies to
one fixed suffix map only; no general speed or dynamic-cache bound.

A physical implementation is warranted by this screen only if **each of
the four roster/budget cells** saves ≥5% expert file bytes, never increases
aggregate H2D, and strictly saves file bytes on ≥6/8 prompts. Publish all
cells, including failures, without tuning the rule or replacing any text.
No latency, language quality, observed changed placement or peak-memory
claim from counterfactual bytes. The existing serial/read-ahead clock and
its registered endpoints remain independent.
