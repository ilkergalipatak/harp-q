# Exact two-level recoding at the old gate/up byte budget

Separate weight-only question, after the fixed-parent histogram fell short.
Instead of predicting a low digit within four fixed contiguous groups,
can a different grouping of the **16 original Q4_K symbols** improve the
mandatory two-bit reconstruction, while retaining an exact two-bit child?
This is a proposed private bank, not a drop-in change to HQRPAIR1 bytes.

Per layer/role, select one of eight contexts **before reading any digit**:
for nonzero native step, count how many thresholds 2,4,...,14 satisfy
`native_min_offset >= threshold * native_step`; if step is zero use 0.
Both affine fields are mandatory; no hidden value or side bit selects a
context. Count native symbols using squared native step as weight. Fit
on even 128-row stripes only. For each context minimize fitted SSE over
**all** partitions into four groups of four symbols and FP16-rounded
weighted means. Enumerate optimal pairs of 4-sets within each 8-set, then
complementary pairs of 8-sets; use numeric-lexicographic subset order
and first minimum at ties. Sort the four groups and their members before
encoding. Parent stores the group ID, child the member ID; their pair
must restore every native symbol, including unobserved symbols.

Controls are installed HQRPAIR1 and contiguous groups fitted to the same
training weights and eight contexts. Empty groups use their four-symbol
arithmetic mean. Report held all/actual unpaid error and layer wins; also
solve on held unpaid counts solely as an **optimistic oracle** for this
particular representational class, not as a selectable candidate.
Price one inverse dictionary (8 bytes of nibbles per context) plus four
FP16 centers per context, the descriptor and all old named bytes until
a full repackage demonstrates otherwise. Same 1,904 purchases and same
parent/child payload sizes; both logical and aligned budget must fit.
Advance to full-bank emission / A language checks only at ≥5% lower
held-unpaid SSE per role vs **both** controls and improvements vs both
in ≥24/32 layers per role. If it misses, neither reuse the held oracle
as a model nor run an expensive language panel for this codec.

## Result

Of 512 fitted layer/role/affine contexts, 187 used a noncanonical grouping.
The inverse map and FP16 means each used 4,096 B. Logical price
1,673,910,569 B; aligned catalog/selected payload/index 1,673,912,320 B.
These are priced layout components, not a deployed transformed weight bank.

| Lower SSE on 880 held unpaid stripe pairs | Gate | Up |
|---|---:|---:|
| Fit vs installed HARP parent | 1.460% | 1.334% |
| Fit vs matched affine-conditioned contiguous groups | 0.0332% | 0.0199% |
| Held-optimal grouping vs same matched control | 0.0440% | 0.0260% |

The fit beat the matched control in 32/32 gate layers and 29/32 up layers.
Even optimizing directly on the evaluation weights for this restricted
class fell short of 5%. **Stop:** no full repackage, language run, or
holdout-driven dictionary. This does not rule out vector or activation-aware
codes. The [histogram report](MISTRAL_PARENT_HISTOGRAM.md) lists the
shared reconstruction commands and on-host evidence identities.
