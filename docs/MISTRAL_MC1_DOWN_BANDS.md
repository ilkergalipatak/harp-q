# Down-projection leaf screen: optional last stage, fixed lower prefix

Freeze before opening mask energies or output errors. Independent of the
ongoing matched-history decode panel: do not use its losses to choose this
policy. Motivation: all 32 down projections are disk misses at both
registered host caps in the original slot table. The H2D reuse floor rules
out substantial savings by rearranging unchanged packets alone.

* Fixed MC1 down weights, 28 W6 and four W8, 4,096 outputs × 14,336
  inputs. For each matrix, retain its complete lower prefix; only its
  last 2-bit stage becomes addressable by 224 contiguous bands of 64
  input channels (65,536 payload bytes/band over all outputs). Read
  112 per token, on disk misses only. No stage is used without its
  ancestors. No permutations, fit, layer substitutions or quota search.
* Charge full original framed lower stages. Replace the final framed
  stage with selected raw band bodies plus an 8-KiB SHA directory and
  a 4-KiB identity/parent header, conservatively reread per matrix.
  Charge a 4-KiB GPU selection table per matrix and all selected payloads,
  other paths unchanged. Report **modeled** bytes at both caps against
  verified observed totals. Require ≥5% less total file **and** H2D at
  both budgets. This is a layout hypothesis, not an implemented reader.
* Use all 12 × 32 saved down inputs in each earlier GPU corpus capture
  (`qhost.TyC18z/capture`). They come from a predecessor, **not** from
  MC1's new trajectories. Choose the 112 largest sums of squared inputs
  per token and layer, tie by lower band ID. Static control uses the
  same quota ranked by total energy of the **opposite** source's 12
  inputs at that layer. Full and truncated controls use all/no last
  bands. The selector never sees weights, targets, or future inputs.
  Static is an offline cross-source comparator, not a deployment fit.
* With genuine authenticated MC1 stripes, let D = W(full) − W(prefix).
  Per token/layer accumulate squared Euclidean missing-output error
  `||D ((1-mask) ⊙ x)||²` using FP64 dot products. Sum squared errors
  before dividing within each source. A dynamic candidate qualifies
  for full-model development only if dynamic SSE ≤50% of truncate-all
  SSE **and** ≤90% of static SSE on each source, as well as the traffic
  gate. Record individual errors, mask digests and selected disk runs.
  Do not infer next-token loss, speed or cross-machine generalization.
