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

### Result: passes same-shape teacher scoring, not online equivalence

All six WSL2/ext4 GPU 0 scopes completed (RTX 4090, driver 610.88,
zero swap, no OOM). Every position used its own physically verified page
queue; changing the last 48 inputs left all first-16 logits and ranked
choices bit-identical in both sources. On each original row all 64
score vectors and all 2,048 ranked selections were bit-identical between
the 2 and 4 GiB host limits. These are **two** distinct original histories,
not four independent texts. Maximum tracked Torch reservation was
1,734,344,704 bytes, not a whole-client VRAM measurement.

| Source | Physical NLL; difference vs archived dense (nat/token) | Same-shape dense: max abs / rel; changed sets | Online 16+48: max abs / rel; changed sets | Changed greedy IDs vs dense / online |
| --- | ---: | ---: | ---: | ---: |
| WikiText | 2.17059081; +0.00000118 | 0.00017834 / 0.00001021; 0 | 0.03037262 / 0.00159169; **11** | 0 / 0 |
| Shakespeare | 3.57895523; −0.00000061 | 0.00006962 / 0.00000270; 0 | 0.00002337 / 0.00000101; 0 | 0 / 0 |

Against dense, ranked lists (not sets) differed at 3 / 1 layer-positions
for WikiText / Shakespeare; against online at 190 / 2, including the
11 WikiText set changes (88 substituted pages). The first was at
zero-based position 8, layer 3. The near-zero row loss gap and unchanged
greedy IDs do not erase that failure. This scorer is qualified on these
rows for testing **known histories**; no equivalence for online generation.

| Host cap | Original 16+48 file bytes | One 64-block file bytes | Reduction |
| --- | ---: | ---: | ---: |
| 2 GiB | 172,714,098,688 | 8,872,001,536 | 94.86% |
| 4 GiB | 87,364,206,592 | 8,872,001,536 | 89.84% |

Per original row at either cap, H2D fell from 188,366,716,928 to
8,758,231,040 bytes (95.35%). One cold acquisition of each mandatory
projection replaces repeat reads; residual selections still depend on
the current layer/position. Totals count actual requested payload, not
physical NAND, bandwidth or a measured latency gain.

Protocol `6be6458`, worker/auditor `7cdb207`. Use the [teacher64
launcher inputs](MISTRAL_TEACHER64.md) with `--causal-block64` and a
fresh study directory. Replay with `PYTHONPATH=src:scripts python
scripts/audit_mistral_block64.py STUDY RECEIPTS_SHA WIKI_CONFIRMATION`.
Mac replay matched the WSL report byte for byte; the WSL regression
passed 1,136 tests. [Checksums](evidence/mistral-block64.sha256).
