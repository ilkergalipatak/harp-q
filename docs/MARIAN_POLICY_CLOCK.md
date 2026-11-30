# Cost of adaptive Marian translation versus a folded static deployment

## Registered comparison

Before collecting timings: compare the [qualified wide dynamic](MARIAN_CACHE_CLOCK.md)
and [fold-once static](MARIAN_STATIC_PHYSICAL.md) paths, without changing their
calibration. Use only the existing 256 WMT segments (170 documents), no new
text or tuning. Six decoder fc2 projections differ, the shared backbone does not.
Folded static is an eligible comparator because all six unpacked W4 matrices
already fit. Wide dynamic uses extra code slots; this is **not** an equal
allocation or an equal-quality comparison.

Eight fresh sequential GPU 0 processes: first greedy translation, then teacher
forcing. Within each task: wide then folded (forward panel); folded then wide
(reverse panel). Always warm up on the first two canonical sentences; exclude
them from scoring. Same batch one, two CPU threads, 4 GiB host/no swap,
offline namespace and synchronized decoder clock as the old clock. Report
projection installation plus whole-model CUDA upload separately, excluding
prior shared state load and CUDA initialization; this isn't process launch TTFT.
Per-sentence timing includes encoder, cache-tag reset where applicable, first
ID and remaining decode; excludes receipt aggregation/serialization. The
dynamic selector and its per-step physical instrumentation remain in the clock.

Primary endpoints: (1) natural free translation ms/source, allowing real output
lengths to differ, (2) subsequent teacher decoder-call ms on identical target
positions. For each report dynamic/folded ratio of pooled means, absolute cost
in ms and pooled p50/p95; report both round ratios. Two-sided 95% percentile
interval for ratio, drawing 170 documents with replacement, preserving all
their segments and both paired rounds, 5,000 draws seed 620429. Call an endpoint
slower (faster) only when both round ratios and its interval are above (below)
one; otherwise inconclusive. No post-hoc passing subgroup. Intervals measure
panel sampling, not hardware variation; there are only two temporal repeats.

Reject incomplete, overlapping or reused workers, wrong setup or memory
envelope, changed part hashes, or any warm-up/scored ID, stop, loss bit, band,
range or transfer receipt differing from that arm's own pinned qualification.
Do not require the two policies to generate the same free translation. Relate
cost to the previously measured +0.341 chrF2 points on this **same** panel;
this is not an independent quality replication or a whole-model baseline.

## Result: the quality gain has a measurable latency cost

Both registered endpoints were **slower** with dynamic selection, in both
orders. Single WSL2/ext4 RTX 4090 (GPU 0), driver 610.88, torch 2.7.1+cu126.
All eight fresh processes reproduced their own qualified warm-up and scored
outputs and physical receipts, including every teacher loss bit. No OOM.
The figures pool two traversals of the same panel, not 512 distinct sources.

| Primary metric | Folded static mean / p50 / p95 ms | Wide dynamic mean / p50 / p95 ms | Dynamic minus static mean | Mean ratio [95% document interval] |
| --- | ---: | ---: | ---: | ---: |
| Free sentence | 238.85 / 237.24 / 498.98 | 466.42 / 447.73 / 974.39 | +227.58 ms | 1.953 [1.920, 1.989] |
| Matched teacher continuation call | 3.709 / 3.651 / 4.110 | 7.061 / 6.919 / 8.729 | +3.352 ms | 1.904 [1.892, 1.916] |

Round ratios: 1.943 and 1.963 free; 1.906 and 1.902 teacher. Free lengths
differ (17,464 dynamic vs 17,169 folded); the matched teacher comparison
fixes length and input history, **17,959 subsequent calls** each round per
arm. The 256 first calls are excluded from that endpoint. Free-length
differences cannot explain the whole cost; the test does not split selection,
I/O, unpacking, arithmetic and instrumentation into causal components.

Dynamic optional fc2 file/H2D bytes per traversal: **1,719,705,600 /
2,129,723,392** free, **1,922,785,280 / 2,348,384,256** teacher. Folded:
zero during decode, but six 40 KiB reads at admission and six 4 MiB
matrix uploads. No claim about total NAND traffic. Projection installation
and model upload took 312–319 ms dynamic vs 161–167 ms folded; separate
from the reported sentence clock. Torch peaks 374,109,696–376,616,448 B
dynamic vs 348,291,072–350,798,336 B folded (not whole-device VRAM).
Across all scopes host peaks were 944,631,808–1,110,994,944 B.

**Decision:** for this resident-base setup use folded static if latency is
the objective. Wide dynamic bought **+0.341 chrF2** on this same panel; it
did not jointly win quality, memory and latency, nor pass the original joint
FP32 gate. This result does not rule out on-demand policies for models whose
useful weights cannot fit. Do not relax the quality gate or tune on these
documents to turn a tradeoff into an overall win.

WSL `wmt-study/policy-clock-v1`, worker `554940c`, audit `3b33c23`.
Replay: `PYTHONPATH=src:scripts python scripts/audit_marian_policy_clock.py
WMT_STUDY POLICY_CLOCK POLICY_CLOCK/receipts.sha256`.
See the [eight manifest pins and result SHA](evidence/marian-policy-clock.sha256).
Independent Mac replay of the raw GPU records reproduced identical result bytes.

### Secondary diagnostic: does a cost remain on GPU-only continuation calls?

Specify before looking at subgroup timings. Use only the four already
sealed teacher-clock workers, never free translations (histories can
diverge). Match the same sentence and target position in both policies
and both orders. Drop exactly the first call of every scored sentence;
never include a warm-up. Classify by the six **observed wide-policy**
projection sources: all GPU hits (no optional read or H2D), no file but
at least one RAM→GPU copy, or at least one file read. Folded uses the
same positions, not its own grouping. Publish all three cells, including
empty ones; their call counts must sum to 17,959 per round. Report
distinct calls and documents, both round ratios and pooled mean
milliseconds. Compare a stratum descriptively only if it has ≥100
distinct calls in ≥20 documents; do not change the primary result.
These are not randomized interventions. A persistent gap on existing
all-GPU hits can motivate profiling selection/unpacking/computation,
but is not a bound on the effect of making *every* request a hit.

**Result (existing WSL GPU 0 records; no new model execution).** All
17,959 subsequent teacher positions matched in both orders. Counts below
are distinct calls, not the sum of repeats. Means pool both orders; each
ratio compares the two policies in one round on the same positions.

| Wide policy: six requested fc2 bands | Calls / documents | Folded / wide ms | Wide/folded ratios (rounds 1, 2) |
| --- | ---: | ---: | ---: |
| All six already on GPU | 57 / 38 | 3.712 / 5.577 | 1.504, 1.501 |
| No file read, at least one RAM→GPU copy | 850 / 160 | 3.711 / 5.849 | 1.580, 1.572 |
| At least one file read | 17,052 / 170 | 3.709 / 7.126 | 1.923, 1.919 |

The **all-GPU cell is under-supported** (57 < 100): no conclusion about
the all-hit regime. A gap remains in the supported no-file/RAM-copy
cell. Disk misses alone do not describe the observed policy cost; this
analysis cannot split host selection synchronization, copies, unpacking,
matmul or instrumentation. These are classifications of optional bands,
not whole-host SSD counters. The original static-vs-dynamic result stands.
Use a controlled phase profile before redesigning the cache.

Reproduce with `PYTHONPATH=src:scripts python scripts/audit_marian_hit_cost.py
WMT_STUDY`. Registration `4355e1d`, analyzer `c10ace5`; both WSL and
Mac replay of the [sealed clock](evidence/marian-policy-clock.sha256)
produced SHA-256
`517fbe9b7fc985fe9f650835dabf68dd3e7b21a609158b8d8bda4675ef6aa944`.
