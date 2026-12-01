# Which Mistral MLP matrix buys more quality at a fixed leaf budget?

Calibration protocol frozen before opening the three scores. WSL2, RTX
4090 GPU 0, Mistral-7B-v0.1, original W6 gates, attention W8; unchanged
MC1 down depths (four layers W8, remaining W6), W4 up parent with W6
on selected rows. No fitting new gate weights. Use only the previously
sealed 32 × 65 WikiText train IDs of qgroup/fit. Verify source and
interval disjointness from all 64 PROMPT_DEV windows before computing.
Neither dataset is a new external test. Do not mount external panels,
protected reserve or PROMPT_DEV tokens.

Use the original up permutation and current SiLU gate energies (32 output
channels/band). Rank down bands by the actual gated MLP input squared
energy (64 contiguous input channels/band). Tie by lower physical ID;
never consult targets to choose a packet. Every selected stage retains
its ancestors. Predeclare three per-layer, per-position quotas:

| Placement | up bands (of 448) | down bands (of 224) |
|---|---:|---:|
| Center | 59 | 112 |
| More up | 75 | 104 |
| More down | 43 | 120 |

All three request 283 × 32 KiB in optional **weight bodies** per layer
and position. Under cold exact reads, a resident up catalog and identical
parent placement, additionally charge 12 KiB on file for the MBL1 header
and directory and 4 KiB on H2D for its slot map. These are requested leaf
bytes, not observed SSD, link traffic, D2H routing bytes, warm-cache
traffic or a latency result. The numerical oracle really reads complete
authenticated stages (5,880,938,496 bytes per full-panel forward).

Three separate 4 GiB/no-swap GPU workers. Check all 224 projections, all
64 route records and independent CPU mask witnesses for two positions
at each layer and matrix. Check partial down products against an explicit
FP64 row reference. Primary language endpoint: positions 17–64 (1,536
paired targets); first 16 descriptive. Bootstrap 32 whole paired calibration
windows, 10,000 PCG64 draws, seed 620478. For three pairwise contrasts use
two-sided Bonferroni percentile intervals (98⅓% each, nominal 95% family).
Advance a shifted quota only if it beats **both** other arms in the suffix.
If neither wins, do not sweep this fit for another quota. Passing this
calibration screen is not an external Q4, physical throughput or publication
win. Before any full-model deployment claim, qualify the actual selected
file/H2D transfers, including metadata, at equal budgets.

## Result: same leaf bytes, no winning global quota

All three isolated full-model numerical runs completed: 32 × 64 targets,
224 projections per arm, identical mandatory depths and dense stage bill.
All route witnesses and hybrid down checks passed. Primary paired ratios
(positive = left has higher PPL; adjusted two-sided intervals):

| Left minus right | Suffix relative PPL | Windows favoring left / 32 |
|---|---:|---:|
| Center vs more up | −0.044% [−0.301%, +0.212%] | 17 |
| Center vs more down | +0.021% [−0.197%, +0.227%] | 16 |
| More up vs more down | +0.065% [−0.210%, +0.351%] | 16 |

All first-16 intervals also included zero. Neither shift qualifies; **do
not advance a quota or tune another one on this fit**. Post hoc, even an
informed oracle picking the best of these three complete trajectories
*once per window*, using the future suffix labels, would reduce suffix
PPL by only 0.341% versus center on these windows (center/up/down best
in 10/9/13). This is not an implementable policy, an upper bound for
per-layer selection, or evidence that the existing external gap closed.

### What actually crossed the file and GPU boundaries?

Replay row 0, position 64 in layers 0 and 1 for each arm using the
scored up/down ranks. For all six requests, guest `O_DIRECT` exact-range
reads (verified SHA/CRC) and pinned host→GPU copies with byte-for-byte
GPU readback gave **9,285,632 file bytes and 9,277,440 H2D bytes** in
optional bodies/metadata per layer. These are not per-token whole-model
counts. Per layer, a separately charged 132,692-byte up catalog was
resident in host RAM. Verified parent prefixes were read and uploaded
once before replaying that layer's three requests; their bills are in
the physical receipt, not in these optional totals. D2H validation copies
are not weight H2D. Logical file ranges varied despite equal bytes:

| Layer | Center up/down extents | More up | More down |
|---|---:|---:|---:|
| 0 | 14 / 54 | 19 / 55 | 8 / 56 |
| 1 | 37 / 53 | 42 / 56 | 29 / 53 |

Extent counts exclude the separate down metadata read. No clock, serving
throughput, hardware PCIe counters or physical NAND claim. Nothing was
downloaded; the 67-document reserve remained closed. Next mechanistic
question: **which specific leaves**, at unchanged cardinality, reduce
error in the final MLP output rather than merely covering high input
energy? Test on separate existing training inputs with a deployment-feasible
selector before exposing another model-quality panel.

Input preflight for that next step (no scores opened): the existing
qswap fit has 32 × 65 tokens, SHA-256
`697b2c139e367fcb5f4dbf077f213ee2046595878fd685a1c0e18dad334300e8`.
The closest window starts to qgroup/fit and PROMPT_DEV are 1,219 and
2,221 source tokens apart respectively; qswap/fit and qgroup/fit also
share zero exact 12-token strings. All three seals bind the same train
split. This is a distinct calibration set, not a publication holdout.

### Reproduction

WSL experiment under `deployment32-v1/mlp-leaf-cal-v1`; [receipt hashes](evidence/mistral-mlp-leaf-trade.sha256).
The `source.tgz` snapshot contains the exact score worker; `audit-src.tgz`
overlays it for physical validation. Run `run_mlp_leaf_trade_wsl.sh` in
an attached WSL session with the root, source, fresh output, Python, fit
IDs, fit seal, dev seal, checkpoint, original pack, CRC library, up maps
and MC1 pack, in that order. Keep real panel files except fit IDs hidden.
Run `audit_mlp_leaf_trade.py RUN CENTER_SHA UP_SHA DOWN_SHA`.
The physical checker takes RUN, grouped up pack, MC1 pack, pinned fixture
JSON, MBL1 leaf directory, CRC library, fresh output, then those same
three digests. Use the same 4 GiB/no-swap, GPU-0-only offline sandbox,
with a writable `TMPDIR` under that output. The initial physical scope
had no writable temp path and failed at import, before any weight transfer;
only `physical-v1/physical.json` is evidence. On Mac run
`replay_mlp_leaf_trade.py RUN PHYSICAL_JSON PHYSICAL_SHA CENTER_SHA UP_SHA DOWN_SHA`.
It independently recomputes the paired intervals via per-window resampling
counts and reconciles the six observed file/H2D and extent counts.
