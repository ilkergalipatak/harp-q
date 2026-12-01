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

## Compulsory-fill result

Both orders, both histories and both budgets passed the independent checks.
With one GPU slot, every change of selected band in a given layer requires
one upload; the achieved H2D bytes **equal** the minimum for each schedule.
The paired schedule **increases** narrow H2D vs warm serial: free
+2.843% / +2.889%, teacher +1.992% / +1.957% (forward / reverse).
No replacement rule on those arenas can cut both tiers by 10% at both
budgets for this schedule and comparator. Do not launch that GPU trial.

| History / GPU,host slots | Max file savings vs warm serial LRU, forward / reverse | Max H2D savings, forward / reverse |
|---|---:|---:|
| Free, 1/2 | 20.66% / 20.56% | −2.84% / −2.89% |
| Teacher, 1/2 | 21.29% / 21.12% | −1.99% / −1.96% |
| Free, 2/4 | 38.10% / 38.06% | 20.66% / 20.56% |
| Teacher, 2/4 | 38.86% / 38.77% | 21.29% / 21.12% |

Positive values are optimistic, independent one-tier ceilings, not a
deployable joint policy. Across all eight cells the paired *floor* is
higher than the serial *floor* for each tier. Thus the wide-budget headroom
against serial **LRU** need not come from pairing. No new translation or
speed measurement; no use of future IDs in the serving code.

Worker `c003d43`, same WSL directory; run
`scripts/screen_marian_retention_floor.py WMT_STUDY`, then rerun with
`--mandatory-against RELAXED_JSON`. Results were byte-identical between
WSL and Mac. [Code and output hashes](evidence/marian-retention-floor.sha256).
