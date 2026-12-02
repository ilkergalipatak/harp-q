# Can smaller exact refinements close the gap to static three-bit weights?

Weight-only feasibility check, fixed before ranking. Keep the native Q4_K
parent, its installed centers and the exact two-bit refinements. Compare
with SQ3A0001 on **all** gate and up weights of all 32 layers. Each tile
is 128 rows by 128 columns; buying a child eliminates that tile's entire
weight SSE relative to Q4. All other model tensors are common. No text,
activation, new shard or language panel. This is not a timing test.

Give HARP every possible advantage: charge only the mandatory parent
payload (1,174,405,120 B) and the selected residual payload, **no metadata
at all**. Use the old generous all-in cap (1,673,914,919 B), not the
lower actual price of the static comparator. Compare two optimistic
oracles: buy paired gate/up tiles (8,192 B) or buy each role independently
(4,096 B). For each case select the largest true summed tile errors globally,
ties in layer/stripe/column/role order. Since each item within a case
costs the same and the errors add, sorting gives the exact minimum pooled
weight SSE within the case, not a predictor trained on evaluation text.

Cross-check the old stride and the static errors on odd stripes against
the prior study before interpreting the result. Report separate role and
pooled errors, capacities and minimum optimistic payload to reach the
static pooled SSE. If even the independent-role relaxation cannot match
static, do not implement or time either layout on this weight-only rationale.
This cannot exclude a language-aware policy that tolerates more weight SSE.

## Result: the strongest allowed placement still misses

On WSL2, physical RTX 4090 GPU 0, we scanned both sealed HQRPAIR1 banks
once across 114,688 paired tiles (229,376 role tiles), without language
inputs. GPU FP64 step-weighted digit SSE reproduced the prior all-odd and
unpaid-odd layer errors (relative tolerance 2e-11); the static held
gate/up totals independently matched to 1e-5 absolute. All-weight static
gate/up SSE: **417.133 / 339.847**, pooled **756.980**.

| Best allocation below old cap, all metadata free | Children bought | Gate / up SSE | Pooled / static | Minimum payload to match static pooled SSE |
|---|---:|---:|---:|---:|
| Paired, 8 KiB each | 60,975 | 918.989 / 778.217 | 2.242× | 1,913,995,264 B |
| Independent roles, 4 KiB each | 121,950 | 16.353 / 1,557.860 | 2.080× | 1,895,022,592 B |

The independent solution spends disproportionately on gate because we
minimized the **sum**, not equal per-role loss. Even allowing that freedom
requires 210.865 MiB **over the cap** just to match static pooled SSE.
An independent partial-sort and ascending-threshold check on the saved
arrays reproduced both minima. No timing, model NLL or physical tile
format was inferred. Do not spend a language panel on this weight-only
ranking. A new parent representation or a different, explicitly
language-sensitive objective is a separate hypothesis.

Replay: run `scripts/bound_recoverable_tiles.py BANK STRIDE HISTOGRAM_STUDY`
on the scoped GPU in a fresh output directory. Inputs are the private
HQRPAIR1 bank and original histogram receipt. The recorded run used
separate GPU scan and CPU selection scopes. See the
[compact identity ledger](evidence/mistral-parent-digit-studies.sha256);
the tile arrays remain on WSL.
