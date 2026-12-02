# Sustained V4 replay on two previously untimed histories

Register before timing: use existing sealed C rows 16 and 48 in index order;
the cache placement was fitted on A and must not change. These are new latency
histories, not a new language test set. Each full Mistral-7B run consumes all
64 history tokens serially, carries its own GPU KV, warms up on the first 16
and measures the remaining 48. Targets and dense ranks are auditor-only.
No new downloads. Physical WSL GPU 0, 4 GiB host limit, zero swap, eight
host gate threads. Defer longer 2 GiB runs until this replication is known.

Three arms: blocking queue HARP, queue HARP with parent DMA overlap (add
four-worker frame verification only if its independent 4 GiB gate passes),
and the same Q4_K_M control with ten GPU layers as the smaller-board study.
Compare HARP candidate → blocking → Q on row 16, Q → blocking → candidate on
row 48; repeat in reverse order on each row. Sample total board memory at
250 ms for all arms. Report per-row receipt hashes, mean and empirical p95,
guest reads and peak memory; do not label guest reads as NAND bytes.
Require bit-identical live HARP logits/routes across arms and repetitions,
unchanged traffic, and ≥10% mean and p95 gain in *every* internal pair.
Report external quality and speed even when they defeat the proposal.
Small, correlated histories cannot establish a population-level speedup.
