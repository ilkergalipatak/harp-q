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
