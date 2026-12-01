# Same bytes, original up weights, MC1 down refinements only

Preregister before building the alternative. Unlike the [up experiment](MISTRAL_RESIDUAL_CELLS.md),
every position uses the down refinement. Apply the *same* MC1 cell rule
without fitting to exactly 32 down matrices [4096,14336]. Preserve the
original up, gate, attention, shared weights, row order and selected up
budget. Preserve W6 down in 28 layers and W8 in zero-based layers
1, 24, 29, 30. No new model, corpus, bit, scale or substituted layer.
Keep the serving code and both original packs untouched.

Authenticate both BF16 shards, original manifest and all original down
frames. Require identical W2/W4 bodies and all four aligned sizes per
matrix, completely valid candidate ancestry, finite executable prefixes,
and first-stripe NumPy/GPU equality for all four depths on every matrix.
Record actual requested down depth per layer; don't infer it from a name.
Run separate network-isolated 4-GiB/no-swap processes on WSL GPU 0.
On the 64 existing WikiText-train development windows (4,096 targets),
fresh original and candidate fixed/dynamic forwards must reproduce original
control losses and page receipts, exact fixed plans and both aligned bills.
Apply the unchanged up-study decision: both mean NLLs must improve and
dynamic relative PPL change must be ≤−0.2% with one-sided 95% paired
bootstrap upper NLL <0 (10,000 window draws, seed 620472). A failure stops
this candidate without opening external data. No combing the 32 layers.

**Conditional external test.** Only after passing the above, take the
entire two previously sealed 512-window WikiText and Shakespeare panels,
eight original chunks per source, in original order. These are held out
from fitting, not previously unexamined texts. No sequential outcome
peek, rerouting, tuning or subset replacement. Run the unchanged natural
dynamic candidate for each chunk; confirm both old natural controls
against their original receipts on chunk zero per source. Bind all
512×64 input/target histories per source, original micro and real full
33-layer llama.cpp Q4_K_M scores. Check the archived raw Q4 scores on WSL.
Score source-wise old-vs-new and Q4-vs-new. With the 32 contiguous
16-window strata resampled together (10,000 draws, PCG64 620474),
advance only if on **both sources** the upper mean change vs original
dynamic is <0 and vs external Q4 is ≤ln(1.01). Report window and stratum
counts, mean PPL ratios and limits. No pooling; no serving or timing
claim even if successful. A pass would warrant a separate physical
SSD→RAM→GPU qualification at both memory caps.

**Development result.** Both fresh original arms exactly reproduced all window
losses and all layer/page receipts. The fixed arm improved by 0.7051%
relative PPL (−0.0070764 nat/target, upper −0.0027743; 41/64 wins). The
dynamic arm improved by 0.3713% (−0.0037199, upper −0.0005911; 39/64
wins). Each of the four forwards accounted for 5,396,496,384 aligned
reference file bytes. The 4-GiB/no-swap WSL workers and independent Mac
audit agreed: the development gate passed.

Before reading external results, register one descriptive, no-GPU
diagnostic. Scan every original BF16 down weight and both complete
authenticated down packs; recompute MSE separately at W6/W8. Also
aggregate the original/new SSE at the **actual depth recorded for each
layer**, rather than averaging W6 and W8 percentages. Distortion cannot
override either language-quality gate.

The scan covered 1,879,048,192 original BF16 down weights. At the **actual
28 W6 / 4 W8 layer depths**, MSE fell from 1.301015e−8 to 6.388464e−9
(−50.90%). Forcing all 32 layers to W6 or all to W8 for this diagnostic
would give −49.24% / −89.44%, respectively. The Mac replay recomputed
these values from the 32 sealed original/candidate SSE tables, not from
a rounded mean of percentages.

**File-layer check, not an end-to-end benchmark.** The trained MC1 frame
identity is prefixed with `MC1-`; the existing logical stage reader
intentionally disallows hyphens in tensor names. `CellReader` preserves
the logical allowlist and derives the on-disk filename and frame identity
from the validated name. It does not switch the serving kernel. On
WSL/ext4, the real down matrices of layers 0 and 1 each passed four
O_DIRECT prefix reads and the missing-base failure check. The compact
payload's SHA-256 matched independent verified stage bodies. The fixture
withholds only its own links, leaves the original pack untouched, and
places invalid later files beyond the first gap to detect unsafe skipping.

| Available prefix | Aligned guest file bytes per matrix | Compact bytes delivered to host |
|---|---:|---:|
| W2 | 15,728,640 | 15,597,568 |
| W4 | 30,539,776 | 30,277,632 |
| W6 | 45,350,912 | 44,957,696 |
| W8 | 60,162,048 | 59,637,760 |

See the [evidence pins](evidence/mistral-down-cells.sha256). Use the two
existing model shards with `scripts/build_mistral_cells.py --role down`,
`scripts/audit_mistral_down_cells.py` for the development result,
`scripts/measure_mistral_cell_distortion.py --down-admission` for the
weight scan, and `scripts/check_down_cell_direct.py PACK SCRATCH CRC_LIB`
for direct reads on the same filesystem. None of these file checks proves
low SSD bytes/token or measured inference latency.

### External result: the down-only candidate passed both sources

The sealed 18-process GPU-0 run comprised 16 new candidate chunks and
two fresh chunk-zero controls. Each source has 512 windows × 64 targets;
the WSL audit rechecked 8,388,608,000 bytes of archived external FP32
logits, not a new timed llama.cpp run. Mac reproduced the final report
byte for byte from the sealed loss records. Lower perplexity is better;
limits below are one-sided 95% upper **relative PPL changes**, computed
by resampling the 32 contiguous strata within each source.

| Source | PPL: new / original / Q4_K_M | vs original (upper) | vs Q4_K_M (upper) |
|---|---|---:|---:|
| WikiText | 18.4893 / 18.5410 / 18.5567 | −0.2784% (−0.1571%) | −0.3629% (+0.0296%) |
| Shakespeare | 20.7155 / 20.9012 / 20.8902 | −0.8887% (−0.7757%) | −0.8363% (−0.3529%) |

Against original/Q4 respectively: WikiText won 299/252 of 512 windows
and 22/22 of 32 strata; Shakespeare won 370/286 windows and 32/24 strata.
Both sources pass the registered +1% external noninferiority margin;
WikiText does **not** establish superiority to Q4. These panels were
held out from fitting this candidate, not new independent corpora.
No serving speed or hard GPU memory bound follows from teacher forcing.
Recompute with `scripts/audit_down_cell_external.py report` and the
[source, raw-reference and receipt pins](evidence/mistral-down-cells.sha256).

### Physical continuation

Only if the **external** decision passes on both sources, qualify a
separately identified fused MC1 down projection. Never pass MC1 W6/W8
digits into the legacy HQRA kernel: signed residual digits and subcell
indices have different meanings. First compare all four packed prefixes
with the independent NumPy decode on zero, edge and trained data, GEMV
and multi-position input. Exercise absent optional files at the actual
depth returned by the direct reader. No dense weight expansion in the
fused path and no hidden fallback to BF16 checkpoint weights.

Operator witness fixed before the trained GPU test: layers 0 and 1,
input seed 620475, FP32 inputs (random, zero, first/last impulses and
random), one and four positions, real files with contiguous W2/W4/W6/W8
present but W8 requested. Use pinned staging and copy only the returned
bytes. Compare each result to an independent stripe-wise FP64 host dot
of the NumPy-decoded weights: elementwise atol 3e−5, rtol 2e−5,
max row-relative L2 ≤1e−5, and exact zeros for zero input. Repeat at
2/4-GiB host caps without swap; output hashes and byte bills must match.
These are trained matrices with synthetic activations, not decode clocks.

**Operator result (Windows/WSL2 ext4, physical RTX 4090 GPU 0).**
The separate `hq_mc1_project` CUDA 12.9 / SM89 entry point passed all
16 cases at each of the two host limits. The workers read authenticated
frames via O_DIRECT, transferred only the available compact payload from
pinned RAM and accumulated the dot product on the GPU. The separately
counted oracle used a CPU stripe decoder and FP64 dot product; it did
not supply weights or results to the CUDA operator. The guest file/H2D
bills per invocation are the two columns in the file-layer table above
(one upload serves both input shapes in this check). All full output
digests and counters were identical between caps. The largest absolute
error was 3.95e−7; maximum row-relative L2 was 2.08e−7. Host peaks were
503,275,520 / 503,238,656 bytes, no OOM or swap. PyTorch's peak allocated
GPU memory for this operator test was 59,932,672 bytes under either cap;
this is **not** total process VRAM or a full-model memory measurement.

For reproduction build the separate `harpq_mistral_cell_fused` CMake
target (`HARPQ_ENABLE_CUDA=ON`, GCC/G++ 12, architecture 89). Use
`scripts/check_down_cell_fused.py views PACK VIEWS` on the pack's filesystem;
in each fresh no-swap, network-isolated WSL user scope run its `run PACK
VIEWS CRC_LIB MC1_LIB {2,4}` command with those paths read-only. Retain
the full JSON. On either machine, `scripts/audit_down_cell_fused.py STUDY
CAP2_SHA CAP4_SHA` rechecks both workers against the earlier pinned direct
reads and external-quality gate. It does not rerun CUDA on the Mac.

Regression: 1,279/1,279 Python tests passed on WSL (no skips), including
with the legacy HQRA target rebuilt from the shared CUDA source. Its
W2/W4/W6/W8 output bits on the seeded four-position control matched the
archived HQRA binary; both agreed with the FP64 oracle within tolerance.
Mac performed 1,279 Python cases with 32 explicit platform skips and
15/35 native tests executed (20 explicit platform skips, CUDA disabled).

Then, at each existing 2/4-GiB no-swap host limit on WSL GPU 0, take
**row zero in each existing source**, its first 16 IDs only and four
greedy emissions (or EOS). Keep the original GPU weight-slot and Torch
allocator limits (1,008 and 1,728 MiB), row-wise input, active KV on GPU,
QD64 and the original 59-of-448 up selector. Reference: independent,
same-candidate dense full-history scores and ranked bands, no future or
oracle outputs exposed to the physical worker. Require emitted IDs, full
score max abs ≤0.003 and max row-relative L2 ≤0.0001, identical ordered
bands, bit-exact results between caps, and exact package/queue receipts
and actual guest file/H2D bills. Report a rank-only discrepancy separately
but do not count it as strict success. No clocks, external speed claims,
or automatic large physical panel if these qualifications fail.

**Separate, no-GPU feasibility check.** Before opening subset results,
reuse the exact published [physical cohort](MISTRAL_PHYSICAL_COHORT.md):
two existing rows per stratum, 32 strata per source, identical SHA-ranked
row identities, 10,000 paired stratum draws (seed 620433), unchanged row
fidelity tolerance 0.0001 nat. Substitute only the externally sealed MC1
per-window losses for the older HARP losses; preserve all Q4 comparators.
For each source report the old and new dense point estimates, upper limits
and feasible interval for the physical upper limit. This checks whether
the **same difficult design** is now compatible with +1%; it is neither
new held-out evidence nor physical quality measurement. No seed search,
no relaxed thresholds, no automatic large GPU expansion.
