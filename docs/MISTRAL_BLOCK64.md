# Can we score a known 64-position history without streaming the base 49 times?

This is **physical teacher-forced scoring**, not online generation and not
an external latency comparison. Known input IDs can be processed layer
by layer with causal attention; one position's residual pages still
depend on its own activation. Never union page selections, pre-stage a
future choice, read a dense weight oracle, or spill KV. Never use this
path when future input tokens are not known. Compare rather than assume
numerical interchangeability with the deployed 16-prefill + 48-decode path.

Prospective WSL2 GPU 0 study on already sealed WikiText and Shakespeare
row zero (includes the previous WikiText routing failure). Two original
histories at both 2 and 4 GiB host/no swap, same packed W4 base, optional
59 eight-page bands, arithmetic, model, GPU working allocations and
direct queue as teacher64. One 64-position causal forward from empty KV,
224 mandatory projection acquisitions; no original weights, corpus panels,
oracle rankings, shifted target or later history in the worker. Verify all
64 embedding reads, 2,048 position/layer queue receipts and full-vocabulary
scores externally. Two additional 4 GiB shape-matched causality controls:
same first 16 inputs, reverse the last 48 per source. All first-16
score and ranking bits must remain identical to the unmodified 4 GiB run.
Separate scopes in this order: 2 GiB wiki, 4 GiB play, 4 GiB wiki,
2 GiB play, 4 GiB reversed-suffix wiki then play. Fixed before execution.

Require original scores and rankings bit-identical across host budgets;
actual file/H2D per row must equal one old cold base bill + 64 embedding
reads + 64 × 32 independently validated sets of 472 selected 4 KiB pages:
8,872,001,536 / 8,758,231,040 bytes. Six workers: 53.232 GB requested
expert/projection/embedding **file** payload in total (not NVIDIA memory,
NAND traffic, total process I/O or a timing result).

Two separate numerical decisions. For each original row compare all
64×32,000 FP32 scores and ordered page plans (rank-only changes reported)
against (1) the sealed same-shape dense HARP oracle and archived quality
NLL (absolute row mean difference ≤1e−4), and (2) the *actual* original
16+48 streamed execution at the same RAM cap. Existing score tolerances:
max absolute ≤0.003, max relative row norm ≤0.0001, zero changed greedy
IDs or selected page sets. Do not conflate these decisions: if (1)
passes but (2) fails, the path may proceed to independent evaluation as
a distinct physical teacher scorer; it cannot stand in for token-by-token
quality, TTFT or throughput. Keep failures and do not relax thresholds.
No large cohort is authorized by this pilot.
