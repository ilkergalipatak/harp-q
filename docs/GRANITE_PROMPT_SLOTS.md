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

## First scored roster: do not implement this rule

Registration `646efb6`, simulator `020a97a`. The fixed simulation reproduced
all 640 per-step paired read counts, file and H2D bytes at each cap, including
prefill and warmups. On the eight scored continuations, positive savings
below mean *less* traffic compared with the physical fixed-map comparator.

| First roster | Fixed → prompt file B | File savings | H2D savings | Strict file wins | Unattainable best fixed-map file savings |
|---|---:|---:|---:|---:|---:|
| 224/288 MiB | 95,639,076,864 → 95,703,957,504 | −0.068% | −0.023% | 4/8 | 4.738% |
| 384/320 MiB | 80,585,293,824 → 80,650,174,464 | −0.081% | +0.256% | 2/8 | 9.568% |

Even the clairvoyant fixed suffix map with free preloading cannot achieve
5% file savings on the tight first roster. It is **not** a bound for a
cache that changes its map during decode. This is already a joint no-go;
the second roster must still be reported without changing the candidate.
Reproduce with `PYTHONPATH=src:scripts python scripts/screen_granite_prompt_slots.py
STUDY regression` (use `confirmation` on the second archived study).
First canonical output SHA-256: `00e6d468e1e27d7071438f344b5b0ec08438e7ad9c3ab349f3cd8900b7bb38ee`.

## Disjoint scored roster: a small saving, not a replication of the target

Again all 640 physical fixed-map steps at each cap were independently
reconciled. On this roster six of eight prompts saved file bytes at each
cap, but the aggregate did not reach 5% at either.

| Second roster | Fixed → prompt file B | File savings | H2D savings | Strict file wins | Optimistic fixed-map file savings |
|---|---:|---:|---:|---:|---:|
| 224/288 MiB | 95,490,146,304 → 94,325,243,904 | +1.220% | +0.546% | 6/8 | 5.717% |
| 384/320 MiB | 80,669,343,744 → 78,181,761,024 | +3.084% | +0.704% | 6/8 | 12.353% |

**0/4** roster/budget cells passed the joint screen. Keep the fixed serving
placement; do not run or claim a GPU latency comparison of the candidate.
The actual read-ahead clock measures a different change (when to read an
already-selected expert, not which experts to retain). Independent Mac/WSL
canonical results agree for both rosters. Confirmation SHA-256:
`021e024f1263031ded509b4e1719af890e911763baca3501fcebba041a900c1c`.
