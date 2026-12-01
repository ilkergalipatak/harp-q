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
