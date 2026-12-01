# Does selective RAM admission transfer from the cyclic encoder to a routed MoE?

Register before replay. Use both sealed 64-position Granite serial
qualifications: regression and confirmation, two warm-ups and eight scored
fixed requests each. Keep all 24 layers, ordered top eight, W8 for first
two and W6 otherwise, identical prefill and continuation tokens. Fresh
cache per request; score continuation positions 16–63 only. Both
policies act **from the first prefill demand**. This tests a systems
mechanism on existing traces, not language quality or physical speed.

Compare the physical B-frequency selective map against an insert-on-miss
LRU RAM tier of exactly the same size (2/4 full W6 experts per layer at
the narrow/wide budgets). GPU slots stay dedicated to the same 1/2
experts. GPU-destined expert prefixes may not occupy RAM slots; neither
policy retains W8 tails or preloads. Resolve and update RAM in actual
rank order, not from a snapshot at the start of the layer. Charge paired
input/output reads, guest expert file and submitted H2D bytes, including
the extra tail even on a W8 prefix hit. First re-audit sealed GPU
workers, then reproduce every step's physical fixed-map counters in
both budgets before admitting the counterfactual.

Call a direction consistent only if the same policy saves at least 5%
of **the other policy's** continuation file bytes at both budgets on both
rosters, with unchanged H2D and strict file wins on at least 6/8 scored
requests in every cell. Report unfavorable or mixed cells without
pooling them away. A consistent LRU win opens a physical LRU test; a
consistent selective win supports keeping the physical map; otherwise
do not generalize Marian's admission rule. No new assets or GPU runs.

### Follow-up registered before pricing: protect the current router decision

The router already knows the eight selected IDs for **this layer only**.
Compare a causal LRU variant that does not evict a cached prefix still
needed later in the current eight selections. On a host miss, insert in
a free slot or evict the oldest non-protected prefix; if all occupied
slots protect an unconsumed selection, bypass this insertion. Do not
preload or change rank execution order. Apply this rule during prefill
as well. The challenger must beat the stronger *physical fixed* baseline
using the same ≥5% file / unchanged H2D / ≥6 of 8 wins rule in all four
cells. A reduction relative to naive LRU alone is not promotion.

Separately bound what a *perfect*, changing host map could save: keep
GPU allocation and the full ordered route frozen, allow a free optimal
initial RAM map just before position 16 and full knowledge of future
requests **within that one continuation**. For equal-cost W6 prefix file
bytes, retain the soonest-next-use prefixes including the option to
bypass an incoming record. Validate on small traces by exhaustive
state search; check the bound never exceeds feasible policies' per-request
file bytes. Publish it only as an unattainable byte floor. If the causal
rule fails, stop it; the oracle cannot license a GPU speed test.
