# Recheck autonomous Mistral streaming on a different systems pair

Register before inspecting any generated continuations. The original
[two-ready throughput](MISTRAL_TWO_READY.md) and [single-request reference](MISTRAL_AUTONOMOUS_GENERATION_PLAN.md)
used row 128 in two sources. Use instead the first previously executed
stratum-0 windows in the [bounded physical cohort](MISTRAL_PHYSICAL_COHORT.md):
WikiText row 1, Shakespeare row 2. Both were already scored under known
histories. No unopened evaluation rows, redrawing, new weights, tokenizer,
training or data downloads. Separate existing sources, not held-out
language-quality evidence. Require the two new 16-ID prompts, and the
two original prompts, to be distinct. Do not send any continuation.

Six fresh isolated WSL GPU-0 scopes only, **after** the eight Granite clocks.
Unchanged worker, checkpoints, selector, kernel, precision, row placement
and micro batch. Independently roll the quantized dense model (4-GiB host)
once per source, then the real file→RAM→GPU worker once per source at
both 2 and 4 GiB, zero swap. All four physical processes start with empty
slots and keep their own GPU KV. A 16-token prompt and ≤16 self-fed
emissions inclusive of EOS, with the same strict full-logit and ranked-page
criteria as the old study. Compare numerics only until the first differing
input; require a complete common generated trajectory including stop,
and bit-identical scores/choices and IDs across host caps. Reconcile each
real prefill/continuation byte bill. Preserve failures and never replace
a prompt. A genuine EOS is a valid end to the request.

At full horizon the four physical runs request at most ~178.8 GB file bytes
total. The two dense controls request up to 32 × 5,396,496,384 B (~172.7 GB).
These are logical guest file bytes, not new disk space or NAND traffic.
Do not collect or claim speed from these scopes. This is neither the closed
2.27-TB quality expansion nor an external Q4 equivalence test. Require a
passing numerical result before considering a separately timed two-request
replication; do not count this as meeting that speed gate.

Audit note, before reading the new physical outputs: the common historical
page-equivalence helper reports both set and order differences, but its
generic boolean checks only the set. Here a pure ordering difference on a
common history also fails the registered **ranked** comparison. Keep the
old row-128 report and its decision unchanged; replay the same six new
receipts with this explicit check, without changing model arithmetic.

### Conditional two-ready replication (before inspecting these continuations)

Use only this same WikiText–Shakespeare pair and the existing paired
worker; do not substitute a row. First require the six isolated scopes
above to pass **including order**, and independent receipt replay. If
either request stops early, record the valid EOS for the isolated study
but do not open this matched 16+16-token throughput replication. If the
gate passes, qualify four new serial/paired scopes, using the same order,
zero-swap host limits, live GPU KV, and within-request bitwise criteria
as the [original protocol](MISTRAL_TWO_READY.md). Bind the new pair to its
own isolated scores, not the original row-128 report. From the same initial
empty state, serial retains its mandatory cache between requests.

Only on exact qualification run eight new counterbalanced periods in one
boot on idle GPU 0. No timing claims from qualifications. Require lower
guest weight-file and H2D totals for paired service and higher aggregate
tokens/s in **both lane orders at both host caps**. Report mean/p95 ongoing
token intervals separately even if worse. Do not pool the earlier pilot
with this pair to manufacture independent requests; this is not a language
quality or an external-engine evaluation.

## Isolated result: identical generated tokens, one ordering discrepancy

All six isolated processes finished on WSL2/ext4, RTX 4090 GPU 0, driver
610.88, batch one, no swap/OOM. Both independent quantized dense references
and all four streaming processes emitted 16 tokens and stopped at the
horizon. No future IDs were supplied. Each request consumed 31 positions
(16 prompt + 15 fed-back outputs), giving 992,000 FP32 score comparisons
and 992 ordered layer choices per source and host cap.

| Source (both caps) | Matching generated tokens | Worst absolute / maximum row-relative score error | Different page sets / different ranked layer choices |
|---|---:|---:|---:|
| WikiText row 1 | 16/16 | 0.00007296 / 0.00000383 | 0 / 0 |
| Shakespeare row 2 | 16/16 | 0.00003815 / 0.00000393 | 0 / 1 |

Errors rounded up. The two physical host caps agreed bit-for-bit in full
scores, ranked choices and emitted IDs for **both** requests. Versus the
rolling dense reference the Shakespeare discrepancy is identical at both
caps: zero-based input position **29**, layer **28**, band ranks **41–42**
(42nd and 43rd). Dense ordered the two bands **338, 390**; streamed
ordered **390, 338**. Both are inside the selected 59, not a cutoff swap.
All 472 physical 4-KiB page IDs at this layer/position are identical
after sorting. Both workers' real queue receipts show 48 contiguous
extents, 48 completions and 1,933,312 bytes. This swap did not fetch a
different page. It does not explain *why* the numerical ranks changed.

Per request, each physical prefill requested 5,902,041,088 guest file B
and 5,788,270,592 H2D B. The 15 subsequent calls requested 52,128,768,000
vs 25,456,926,720 guest file B at 2 vs 4 GiB (−51.17%); H2D remained
57,055,764,480 B. Maximum physical host peaks were 2,055,467,008 /
3,748,024,320 B; all physical Torch reservation peaks 1,723,858,944 B.
Not total process VRAM, SSD NAND writes/reads, BF16 parity or speed.

The initial set-only report is preserved as `verified.json`. The
registered ordered decision is **false**, in `ordered/verified.json`:
WikiText passed; Shakespeare failed only ordered equality. Do not open
paired qualification or clocks on this pair. A pure permutation was not
relabelled as success; the original row-128 throughput applies only to its
own pair. Mac checked every file in the portable archive, reproduced the
ordered WSL report byte-for-byte and localized the same two band IDs.
Command: `PYTHONPATH=src:scripts python scripts/audit_free_generation.py
STUDY RECEIPTS_SHA CONFIRMATION ANCHOR_MANIFEST --systems-replication`.
Worker `d581e27`, strict auditor `474cded`. [Pinned evidence](evidence/mistral-free16-systems.sha256).
WSL latest regression 1,255/1,255, no skips; Mac 1,255 cases with 30
platform skips and 15/35 native CTests executed (explicit CUDA-off).

Next diagnostic, not a new performance trial: capture the actual squared
activation energies of bands 338 and 390 on each natural path at that
site and at position 28/layer 28 as a neighboring control. Check the
original score/choice trajectories with probes enabled. Replay both
rankers on the same recorded activation and channel permutation to
distinguish an incoming activation difference from a reduction/tie-order
difference. Do not change the selector or open new evaluation rows on
the strength of one permutation.

### Same-input RTX 4090 result: the change precedes the ranker

Worker `8bfead7`: two fresh, network-isolated WSL GPU-0 processes on
the registered Shakespeare prompt (4 GiB rolling dense, 2 GiB physical;
both have zero swap). The probe reproduced each path's own 16 emitted
IDs, 31 × 32,000 FP32 scores bit-for-bit, all 992 ranked layer decisions,
and its original logical I/O. The physical and dense paths are **not**
being claimed score-bit-identical to each other. The growing KV stayed on GPU.

| Position (zero-based), layer 28 | Dense energy(338) minus energy(390) | Streamed difference | Effect |
|---|---:|---:|---|
| 28 (neighbor) | +0.707812592 | +0.707810884 | Same order; both outside the 59 selected |
| 29 (failure) | +0.000006020185 | −0.000007955590 | Ranks 41/42 exchanged; both still selected |

With **either** captured FP32 gate and its same channel permutation, the
dense width-one GPU reduction + stable CPU sort and the streamed GPU
reduction + stable GPU sort reproduced **all 448 FP64 energies exactly**
and the same 59 ranked bands. All four site/input combinations passed.
At position 29 the natural incoming gates differed in 12,774/14,336
channels; RMS difference 3.78e−7, maximum 3.10e−6. The 59th–60th energy
gap was ~0.0130 in both, far from the exchanged ranks. The swap is
explained by a change in the incoming activation, not by a tie, the two
sorts, a different on-disk packet, or a different RAM cap. This does
**not** identify the first upstream operation producing different gates.
No selector patch, threshold relaxation or promotion of the rejected pair.

Mac verified the portable archive and reproduced the WSL non-GPU report
byte-for-byte. Reproduce from [these pins](evidence/mistral-rank-witness.sha256)
with `scripts/audit_free_rank_witness.py STUDY ISOLATED_PARENT RECEIPTS_SHA`;
add `--cross-on-gpu` only on admitted WSL GPU 0. WSL
`free16-systems-v1/rank-witness-v1`. No performance clock.
