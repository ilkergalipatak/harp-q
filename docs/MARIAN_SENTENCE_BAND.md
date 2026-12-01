# Can the first target step choose a useful sentence-local bandwidth reservation?

Trace-only screen; no new weights, translations, or WMT data. Use the 12
authored test sentences from [the six-fc2 pilot](MARIAN_BAND_PILOT.md),
not their score values. Verify dense-dynamic and physical-dynamic selections,
the observed file extents, offsets/bytes, frozen targets and segment ends;
rederive the six fixed bands from the four *separate* calibration pairs.

Candidate: each of six layers chooses its band from the ordinary first
decoder step, then keeps that one optional packet until sentence end.
Compare with the existing fixed calibration band on the *remaining*
positions, on the original dynamic trajectory. Exclude the first selection
from agreement scores, but count its read. No future target available to
the candidate; report a clairvoyant per-sentence per-layer modal choice
only as an unattainable upper bound for matching these tapes. Report all
12 pairwise disagreements and wins/ties/losses. A physical quality pilot
is justified by this mechanism screen only if first-band disagreements
are at least 10% below static overall and strictly fewer on ≥7/12 sentences.
If it fails, do not tune or launch this rule on WMT. Agreement is **not**
translation quality; changed bands may change later activations. Modeled
once-per-sentence traffic is not observed speed or a win vs folded static.

## Result: close the first-band rule

Of 534 layer choices after sentence starts (89 positions × six layers),
the first band disagreed **460** times; the existing calibrated band
disagreed **427** times. First-band won on 1 sentence, tied on 2, lost
on 9. Even the best constant band chosen with complete future knowledge
missed 345 choices. A constant band could reduce this particular cold
uncached trace from 24,821,760 to 2,949,120 optional file bytes, but route
agreement moved in the wrong direction. Do not spend a GPU quality or
latency trial on this rule. This says nothing about translation quality of
the unrun candidate or whether other causal selectors might work.

Registration `e73c8de`. Replay `scripts/screen_marian_sentence_band.py DIR`
over WSL `six-fc2/sentence-band-v1/replay.tgz` (SHA-256
`4f40ce668a0fcf04accc866e538d9684006194ce9671ec1ed52402cd9207096f`).
Original audit: `2c3575a4be14d11a4e31abeb387268f1cdc231c1783f4d5f7912241cab1ee9ed`;
canonical stdout: `ef5941d3cf4ece8e456f3bad2a693275386d22921f9c1bc7949cd18fcded0c06`.
