# Can aligned packet selection rescue this Mistral matrix?

Registered development diagnostic following [the live projection](MISTRAL_LIVE_PROJECTION.md).
Use the unchanged, authenticated layer-16 down-projection pack, with two
column chunks per 128-output-row strip. For each strip enumerate all 16
(left prefix, right prefix) choices. Score the **sum** of the two packet
outputs against BF16 before squaring: the cross term matters. Strip losses
add over disjoint output coordinates. Use exact multiple-choice knapsack
over all 32 strips, charging each selected chunk's complete aligned extent
once per prefix stage, including the mandatory base. No partial-tile reads.

Fit one fixed packet map per budget on all 24 activations of development
history 4; freeze those maps before scoring other histories. Read budgets
are 30 or 45 MiB **per projection call**, the same as static W4 and W6
respectively. No new model or corpus. Capture layer inputs/outputs for
the four distinct histories 0, 1, 2, 3 in the verified incumbent graph
on WSL2 GPU 0; check every score/KV digest against the independent archive.
Do not persist KV. On each test history exclude any identical causal
token prefix or identical target input vector seen during fitting. These
are held apart for this selector, not a new publication-quality corpus.

Report per-history and pooled relative L2 error against the BF16 projection
for static, frozen, and Q4_K, plus a hindsight bound allowed to choose a
different packet map on every actual call at the same per-call ceiling.
Pooling uses sum of squared errors over sum of squared reference energy,
not an average of percentages. Offline full-payload scoring is not measured
runtime I/O. A frozen choice merits a live selective-reader pilot only if
it beats same-budget static on *each* of the four histories at both budgets;
report separately whether it reaches Q4_K. If even the hindsight bound
misses Q4_K, prioritize the encoding rather than tuning this schedule.
Do not claim latency, language quality, or transfer to another architecture.

## Result: no useful gain from moving existing packets

Four full Mistral GPU-0 controls matched all 36 archived score/KV
digest pairs. All 96 positions survived both disjointness tests. Model
scopes had no swap; host memory.high counts 1727/1762/1298/1032 and
sampled board peaks 2538 MiB. No timing admission. The initial supervisor
completed row 0 then stopped before row 1: Windows reported 0 MiB/1%.
The replacement reused only completed row 0, waited for the same 0 MiB/0%
criterion and finished rows 1–3. No raw KV files.

| Per-call cap | Frozen map | Static relative L2 | Frozen | Best possible per-call map |
|---|---|---:|---:|---:|
| 30 MiB | Every chunk W4; 128 packets | 19.5151% | 19.5151% | 19.5136% |
| 45 MiB | Every chunk W6; 192 packets | 11.6056% | 11.6056% | 11.5583% |

Q4_K on the same inputs: **6.9499%**. Even hindsight missed it on
all four histories at both caps. The bound applies only to the existing
64 chunks, each call independently capped; unlike the earlier study it
cannot borrow budget across calls. The selected-only CPU reader replayed
each frozen prefix; its reconstruction matched the independent loss table.
These are aligned extent sizes, not measured inference SSD traffic.

At 30 MiB the hindsight errors by row were 19.0690%, 19.5304%,
19.7134%, 19.8217%; at 45 MiB they were 11.3901%, 11.5650%,
11.5950%, 11.7136%. Raw `report.json` counted one 2.22e-16 SSE
difference in reduction order as a W6 win. The decision auditor checks
the selected packet identities: **zero wins and four identical maps per
budget**. Keep both receipts. Do not build a live selective reader for
these maps. See the [exact-endpoint experiment](MISTRAL_PACKET_ANCHOR.md).

WSL evidence: `packet-quality.N8mSvv` (first supervisor and sealed fit)
and `packet-attached.l9diXU` (completion, raw results, verdict). In the
latter, with the archived WSL paths, replay
`OPENBLAS_NUM_THREADS=4 "$py" score_packet_quality.py score` and
`"$py" audit_packet_quality.py`. Set `MAP_SHA256` to
`3fffc66b59fc8760be5e8fc953585658c6c18c99114c54609df3558ad0c42e60`.
