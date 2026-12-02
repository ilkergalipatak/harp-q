# Equal-price whole-request routing: is there even an oracle opportunity?

Separate diagnostic, after the 3,024-child independent screen failed.
Do not reopen either 256-window panel. Work only on the already designated
A calibration panel, retaining its actual native control and 1,904-child
graph scores. Freeze a single counterfactual: at each layer shift the
original 1,904-child stride one stripe to the right, wrapping at 112.
Both arms must buy the same 59/60 children per layer. Verify full union,
only 224 common children, actual offsets and identical charge per request.
No reserve, mask search, variable budget or timing measurement.

For each history choose the better of the two *whole-history* observed
47-target mean NLLs, then aggregate. Unlike tokenwise minima this is an
optimistic bound for any controller choosing one of these two plans once
per request. The oracle uses future true labels: it is not executable as
a causal router, and offline evaluation really reads both arms. Report
both fixed PPLs, oracle PPL, number choosing the new phase (old on ties),
halves and paired upper vs native, same seed 620735 as calibration.
If the oracle itself misses the 1% calibration screen, do not train a
request router for these two masks. If it passes, only then study a
selector that does not read both banks or future labels.

## Result: do not train this two-plan request router

The new GPU-0 run actually read its different 1,904 authenticated
children; both layouts read 1,673,527,296 B gate/up payload on A. All
3,584 children occur in the union and only 224 in the intersection.

| A, 64 histories | PPL | Relative to native | Upper | Halves |
|---|---:|---:|---:|---:|
| Original phase | 12.16844 | +3.102% | +4.769% | +3.746% / +2.462% |
| Shift by one | 13.22943 | +12.091% | +14.658% | +11.302% / +12.887% |
| Hindsight choice per request | 11.93209 | +1.099% | +2.579% | +1.404% / +0.796% |

Native PPL 11.80235. The oracle chose the shifted layout in 18/64
histories. Even its empirical point exceeded the margin: an actual
whole-request classifier restricted to these two plans cannot do better
on those 64 examples. Not a bound on other masks, layer- or token-level
adaptation or a better base representation. No classifier was fit and
no score from either 256-window panel was used. See the
[WSL evidence ledger](evidence/mistral-recoverable-ladder.sha256).
To reproduce the second plan, pass `--shifted` to both `plans` and
`score` in `scripts/run_recoverable_ladder.py` with count 1,904 and the
A inputs. The ladder audit also recomputes the retrospective oracle.
