# Marian: can a different retention rule matter more than pair scheduling?

Development diagnostic on the existing [two-ready screen](MARIAN_TWO_READY.md).
Keep exactly its 128 adjacent pairs, six separate layers, both orders, two
budgets and free/teacher histories. No model, dataset, tuning, or timing.
Do not reopen the failed LRU joint-traffic gate.

Compute an optimistic minimum for each tier **independently**, separately
for warm serial and paired orders. At each layer the future (only for this
offline calculation) is known. Starting empty, charge one miss if the band
is absent. The currently served band may bypass retention: among resident
bands plus the band just used, retain up to capacity those needed soonest.
Ties at infinity are interchangeable. An exchange of a farther future use
for an earlier one cannot increase the number of hits lost before the
next exchange. Validate against exhaustive dynamic programming on short
sequences. No free look-ahead prefetch, cross-pair retention or cross-layer
sharing. For RAM/file use host slots, for H2D use GPU slots; a serving
scratch buffer is not billed as a retained slot. These are lower bounds on
the observed *inclusive* policy, not a claim of jointly attainable bytes.

First replay the sealed LRU study. Report (i) floor vs actual paired LRU,
(ii) paired vs serial **floors** for scheduling alone within the relaxation,
and (iii) floor for paired vs known achievable warm serial LRU (upper
bound on possible savings for this schedule against that baseline).
Use the prior 10% traffic criterion as a scale, not a new acceptance test.
If floors leave headroom, an online policy would still need an independent
development source, physical traffic verification and a latency trial.

## Relaxed result and a stricter question

Relaxed report SHA-256 `74306993c7cd7695054d6df364256afe8dc9c64beea3b0ec8367164c335152b8`,
identical on Mac and WSL. Paired vs serial floors: file −0.34% to +0.64%
savings, H2D −0.11% to +1.30%. Allowing bypass leaves much more apparent
room vs achieved paired LRU: 32.74–44.03% file, 24.15–33.25% H2D.
These are not realized savings. Worker `260ff3c`,
WSL `wmt-study/retention-floor.FOwSk7`.

**Before running an implementable policy:** in `CachedProjection` the
selected packed code is consumed from a real numbered slot, including on
a miss. It cannot bypass a full array without evicting a band first.
Repeat exactly the prior screen, now forcing insertion on a full-cache
miss: evict the previously resident band with farthest future use **before**
inserting the current band. Prove the small-domain equivalence to exhaustive
mandatory insertion and check bounds against the relaxed floor and achieved
LRU in every cell. With one GPU slot the sequence of uploads should become
unavoidable; if that floor rules out the registered 10% saving vs warm
serial then do not spend a GPU trial on replacements for this two-cap
joint policy. Applies only to the scheduled streams, arenas and byte units
specified above; not to fusion, changed batching, compression or precision.
