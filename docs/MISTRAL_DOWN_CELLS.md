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

### Conditional physical continuation (not a measured result)

Only if the **external** decision passes on both sources, qualify a
separately identified fused MC1 down projection. Never pass MC1 W6/W8
digits into the legacy HQRA kernel: signed residual digits and subcell
indices have different meanings. First compare all four packed prefixes
with the independent NumPy decode on zero, edge and trained data, GEMV
and multi-position input. Exercise absent optional files at the actual
depth returned by the direct reader. No dense weight expansion in the
fused path and no hidden fallback to BF16 checkpoint weights.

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
