# Granite: physical RAM/GPU prefix retention (registered before runs)

Keep the sealed HQRG3201 model, dynamic top-two refinements, GPU 0, and
the two fixed seven-ID histories from the [zero-cache clock](GRANITE_RTN_MIXED.md).
No new training or test data. Freeze placements from *all eight* routed IDs
on development B only (or control: seeded permutations, seed 620417).
Cache only the complete first three stages of the two expert projections.
Never preload, silently drop a selected refinement, cache a decoded weight,
or retain the fourth stage. GPU and ordinary RAM expert IDs are disjoint.
Use 0/0, 2/4 and 4/8 GPU/RAM slots per layer (0/0, 58.5/117 and
117/234 MiB compact-payload caps). The two projections are stored on demand
separately. Caches and KV reset at the start of **each** request; validated
hash metadata and the shared BF16 core may stay resident.

First qualify five cells: zero, both frequency budgets, both seeded controls.
At every position, layer, selected expert and projection audit the file and
H2D bytes, depth and *prior* tier; first touches pay full price. On a GPU
W6 hit, read/upload only the W8 extension when needed. On a RAM hit, read
only the extension but upload the whole requested compact prefix. Compare
every logit hash and ordered choice with the independently sealed dense
oracle, and compare peak retained payload with the independent trace replay.
For a placement traffic win require both byte counters lower than both zero
and capacity-matched seeded, **for each request and at each budget**.
Do not substitute the earlier 64-position forecast for these 7-step results.

If physical parity and traffic gates pass, time zero/small/large/large/small/zero
in six isolated sequential workers (symmetric positions; not randomized).
One unmeasured pair then four measured pairs per worker, alternating request
order, empty caches every request. Identical retention-capable code in every
cell. Synchronize each whole GPU forward; include reads, verification, H2D,
decode and routing. Score last three decode tokens only (24 latencies per
request per arm); report means/p95 and require >=10% decrease in **both**
for each request and budget vs zero. Separate real cache payload, shared
parameter bytes, active KV, CUDA allocation/reservation peak, host scratch,
process RSS and cgroup memory peak; these are not summed as disjoint parts.
Cold payload does not imply cold hardware. No quality re-promotion, performance
claim against other engines, or inference about larger batches/contexts.
