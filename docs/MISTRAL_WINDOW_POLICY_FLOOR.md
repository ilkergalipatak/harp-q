# Can choosing an existing placement policy once per request rescue external quality?

This is a feasibility check on an **already examined** cohort, not a new
holdout, a trained selector or a hardware trial. Before computing the
row-wise minimum, freeze the two candidates: the audited calibrated fixed
eight-page bands and the existing dynamic eight-page bands, same packed
precision and count. No token-wise or layer-wise switching. Keep exactly
the registered [64 windows per source](MISTRAL_PHYSICAL_COHORT.md), 32
strata, target positions, external llama.cpp Q4_K_M scores, seed, 10,000
stratified-pair bootstrap draws and one-sided 95% endpoint as before.

Give an impossible oracle the lower of the two full-window NLLs **after**
seeing all 64 targets in each window. Score that minimum, each fixed
policy alone, the number of times each is strictly best, and the margin
at the upper endpoint against Q4. For any causal chooser of one of these
two whole-window paths, the oracle loss is pointwise no greater, hence
its paired bootstrap upper endpoint is also no greater. If each physical
arm is within ±0.0001 nat/target of its archived dense loss in every
window, the oracle's endpoint minus 0.0001 is a lower bound on the
physical chooser's endpoint. Above ln(1.01) on either source rules out
this restricted approach on the joint cohort. Otherwise the bound is
inconclusive, **not** evidence of a successful causal policy.

No new corpus, shard, forward, speed measurement or deployment policy.
Keep the existing negative external decision and the independent
[autonomous rank diagnostic](MISTRAL_FREE16_REPLICATION.md) intact.

## Result: possible only with a narrow margin on Shakespeare

| Source | Dynamic / fixed / impossible best mean relative PPL | Dynamic / fixed / impossible best upper 95% | Better dynamic / fixed / ties |
|---|---:|---:|---:|
| WikiText | −0.360% / +1.415% / −0.669% | +0.813% / +2.575% / +0.462% | 46 / 18 / 0 |
| Shakespeare | +0.065% / +2.182% / −0.187% | +1.177% / +3.262% / +0.934% | 49 / 15 / 0 |

The hypothetical best chooser does not rule out the restricted class.
Even its Shakespeare endpoint is only 0.066 percentage points inside
the 1% relative-PPL tolerance (conditional physical range +0.924% to
+0.944%). Never use these hindsight choices in generation.
Run `scripts/screen_mistral_window_floor.py CONFIRMATION LANG ANCHOR`
with `PYTHONPATH=src:scripts`. Mac canonical report:
`3a8438a1c09c051aba5bae6590e61dcd36b6767465b809331722de016baf5760`.

## Next: genuinely prefix-only decision on a separate development panel

Before collecting any split losses: freeze the 64 existing micro development
windows (WikiText training split, **not** the two 512-window evaluation
panels). In an isolated 4-GiB/no-swap GPU-0 worker expose only IDs 0–15
from each row. Run the two existing policies: fixed and dynamic. Choose
fixed iff its mean NLL on the 15 visible next-token labels (IDs 1–15)
is strictly lower, ties stay dynamic. No learned threshold, corpus label
or access to future tokens. Seal the 64 choices before the scoring worker.

In a separate 4-GiB/no-swap GPU-0 process run the same two 64-input
forwards as the archived development study. Require exact reproduction
of both old whole-window losses and selected-page receipts before
interpreting the result. Compare chosen vs always dynamic on **only the
49 previously unseen labels per row** (IDs 16–64, 3,136 targets). Report
strict wins/ties/losses, switch count, mean NLL difference, relative PPL
and one-sided 95% window-resampled upper difference (10,000 draws,
PCG64 seed 620471). Advance only on ≥4 actual switches and upper <0.
No hyperparameter search or confirmation run on failure. This uses two
prefix forwards; do not claim a free router, lower I/O, latency, live
generation, external equivalence or generalization to Shakespeare.

**Development result.** Both complete score/selection receipts reproduced
the historical development controls. Fixed was selected on 16/64
requests; on suffix loss these had 12 strict wins and 4 losses, with the
remaining 48 unchanged. Chosen minus always dynamic −0.00120862
nat/target, −0.12079% relative PPL; one-sided upper −0.00016048
nat/target. The predeclared development gate passed, not a Q4 result.
Each dense diagnostic worker read 10,792,992,768 logical packed weight
bytes for its two forwards over the entire batch; both cgroups peaked
at their 4-GiB limit without OOM. Mac independently verified the archive
and reproduced WSL JSON exactly. [Evidence](evidence/mistral-prompt-choice.sha256).

### Prospective first two-source replication against the real Q4 comparator

Freeze before reading split losses: unchanged decision, two complete
already-sealed first chunks (rows 0–63 of each of WikiText and
Shakespeare), chosen by ordinal, not performance. Neither was used for
the development screen; their old whole-window outcomes are known.
Four independent WSL GPU-0 processes with the same 4-GiB/no-swap cap:
Wiki prefix, play prefix, play full, Wiki full. Seal both prefix reports
before either full worker. No new assets. Reproduce each historical full
batch's 64 exact whole-window losses and selected-page receipts for each
policy; stop interpretation if not exact. Verify the external Q4_K_M
model, 33-layer placement, IDs, raw FP32 scores and whole-window losses.
Then compare only labels 16–64 in all three paths; never score the 15
visible prompt labels as a benefit. Export only the paired Q4 target NLLs
for portable replay, not the full raw logits or a new external generation.

Per source: report 64 windows, 3,136 suffix labels, number of fixed
choices, suffix win/tie/loss, chosen vs dynamic and vs Q4. For this first
chunk there are only **four** original 16-window strata: report all four
paired means and the one-sided 95% upper mean resampling the four intact
strata (enumerate all 4⁴ draws). Do not pool sources or use independent
tokens as samples. Continue to the other chunks only if in **both**
sources ≥4 actual switches, ≥3/4 strict stratum wins vs dynamic, mean
chosen loss < dynamic, and upper chosen/Q4 relative PPL ≤+1%. Passing
would authorize a wider check, not show population noninferiority.
Report both sources on failure and don't redraw. These are compressed
reference paths on known histories, not a deployed dual-prefill service.

**External result: stop this selector.** Both prefixes were sealed before
either suffix run. Both full workers reproduced the original losses and
page selections for both arms. Each row below has 64 requests and 3,136
scored suffix targets. A negative relative PPL change favors the chooser.

| Source | Fixed choices | Wins / ties / losses vs dynamic | Strata won vs dynamic | Relative PPL vs dynamic (95% upper) | Relative PPL vs Q4_K_M (95% upper) |
|---|---:|---:|---:|---:|---:|
| WikiText | 18 | 9 / 46 / 9 | 2/4 | +0.0064% (+0.1226%) | +0.8595% (**+1.1156%**) |
| Shakespeare | 9 | 4 / 55 / 5 | 1/4 | +0.0766% (+0.1460%) | −0.3166% (+0.7690%) |

Signed mean NLL differences (nat/target), in original stratum order:

| Source | Comparator | Overall | Four contiguous groups of 16 requests |
|---|---|---:|---|
| WikiText | Dynamic | +0.000064 | −0.000806, +0.001187, −0.001465, +0.001340 |
| Shakespeare | Dynamic | +0.000765 | +0.000156, −0.000094, +0.001581, +0.001419 |
| WikiText | Q4_K_M | +0.008558 | +0.012761, +0.009576, +0.006094, +0.005802 |
| Shakespeare | Q4_K_M | −0.003171 | +0.007541, −0.003114, −0.025127, +0.008017 |

The Q4 margin held on this Shakespeare chunk but not on WikiText;
neither source improved on always dynamic by mean suffix loss. Do not
open the remaining chunks, adjust the threshold, or time this chooser.
The original external logits were verified on WSL; independent Mac replay
of the sealed per-target exports and both policy receipts reproduced the
same decision byte-for-byte. [Evidence pins](evidence/mistral-prompt-first.sha256).
