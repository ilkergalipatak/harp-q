# Learn a dependency-safe host layout globally at a fixed byte budget

Prospective scope: does the prototype need identical host quotas in all
24 MoE layers? No new model or evaluation data. Train one layout per cap
*only* on the original authenticated development-B W6/W8 trace (64
histories × 64 positions). Freeze before opening the new placement bills
on either 64-position roster. Keep the original B-frequency GPU slots,
precision, arithmetic, and per-request reset. No slot migration, preloads
or model recomputation. Compare the **physical** fixed-per-layer layout,
a model-wide W6-prefix-only layout, and a model-wide layout that can
also retain W8 suffixes. Evaluate both test rosters and both budgets.

For each expert count post-first-demand prefix hits and post-first-W8
suffix hits at decode positions 16–63. Count the first 16 positions for
warming but not savings. Benefit is authenticated **file bytes** avoided
on the training traces, not hit count. Use an exact multiple-choice
knapsack under the same 48/96 host W6 payload budgets. A host expert may
have nothing, prefix, or prefix+tail; a fixed GPU parent may have no
host data or its tail only. No standalone tail execution. A compact W6
slot costs 1,277,952 B as before; charge 458,752 padded B + 4,096 B
metadata + 4,096 B alignment per tail. Score in integer file bytes;
iterate layer/expert ascending, keep previous option on exact ties
(none, then prefix, then tail bundle). Do not use evaluation counts
for mapping. Record actual charged capacity, layer occupancy and how
many tails were chosen, including zero.

Before pricing held-out continuations: on dev B recover the old
frequency ranks and reconcile the optimizer objective to chronological
replay for the chosen maps. Require exact agreement with the physical
fixed-layout file/paired-read/H2D bill on every evaluation position.
Promote a candidate only if it saves ≥5% file bytes vs physical fixed,
H2D is identical and ≥6/8 requests save file bytes in each of four
cells. Report optimally allocating only prefixes separately; do not
credit tails for prefix reallocation. These are retained-storage byte
budgets, not a measured process peak. No MoE speed or new quality claim.

### Frozen-map outcome and a separate upper-bound question

The development-only map was fixed as SHA-256
`10e2cc2d59a162b660d26e1a4977b2e92dc2af287b0c0a87850b6acc54f17738`
before evaluation. Joint saved 0.694–0.883% across the four cells;
prefix-only saved 0.406–0.611%. Neither reached 5%; do not run a GPU
clock or retune the maps. Both comparisons were against the physically
tested selective map, not an empty-cache strawman.

Register **before** optimizing on test routes: bound whether any one
unchanging host directory of this specified family could have reached
5% on these same requests. Run the same exact solver with actual future
decode opportunities, charging cold start and all dependencies, (a) once
per scored roster/cap for the best common directory; (b) per scored
request/cap for an even more optimistic individually chosen directory.
Use all eight scored requests (not warm-ups) and both learned and original
layouts as feasible checks. Reconcile best scores against chronological
file bills; require per-request optimum ≤ common-map bill on each
request, and common total ≤ learned/fixed totals. A common bound below
5% rules out this family of static directories **on that roster only**;
a per-request bound below 5% also rules out choosing a different fixed
directory for each request there. Above 5% means headroom, not an
online algorithm or speed claim. No rescore of held-out language quality.

## Results: static trained layouts do not reach the 5% target

File savings vs the physically measured map; positive means fewer bytes.
Hindsight columns are *upper limits* on savings, not executable online
results. All four cells verified the fixed worker's paired calls, guest
expert extents and H2D at every position. Candidate H2D was identical
per position. Evaluations: eight requests × 48 decode positions per cell.

| Roster/budget | Global W6 only | Global W6 + W8 | Joint file wins | Best single common map | Best request-specific fixed maps |
|---|---:|---:|---:|---:|---:|
| Regression/tight | 0.55% | 0.70% | 7/8 | 1.55% | 4.74% |
| Regression/wide | 0.61% | 0.88% | 8/8 | 2.55% | 9.15% |
| Confirmation/tight | 0.53% | 0.69% | 7/8 | 2.02% | 5.30% |
| Confirmation/wide | 0.41% | 0.76% | 7/8 | 3.82% | 11.56% |

Learned tight/wide joint maps contained 46/94 full host prefixes and
**five tails model-wide** at each cap. Charged host bytes were
61,120,512 / 122,462,208 vs 61,341,696 / 122,683,392 for the
48/96-prefix-only maps. Heterogeneous joint layouts used 0–6 and 1–8
prefixes per layer respectively. The optimizer rewarded *bytes saved
after first demand*, not a smaller number of possibly larger reads.

Even with exact future routes, no common static map of this family can
reach 5% in **any** cell. Allowing a separate clairvoyant fixed map for
each request still misses on regression/tight (4.74%); the wide
headroom is not a practical speed result. The bound keeps the physical
GPU placement and model fixed, allows only the specified host prefix
and authenticated-tail records, and excludes dynamic replacement within
a request. Do not promote either learned map, or generalize the bound to
other models, quantization formats, schedules or workloads.

Reproduce with `scripts/freeze_granite_global_residency.py DYNAMIC_B RANKS_JSON`
and then `scripts/screen_granite_global_residency.py MAP REGRESSION CONFIRMATION`
(optionally `--hindsight`). The separate uniform exchange uses
`scripts/screen_granite_retained_suffix.py REGRESSION CONFIRMATION`.
No new prompts, assets, router choices or GPU-executed replacement policies.
Mac and WSL independently reproduced the same four [report/map hashes](evidence/granite-global-layout.sha256).
All 1,344 WSL Python tests passed; Mac ran 1,344 with 32 platform skips,
and 15/35 native tests with 20 platform skips.
