# Final conventional Granite quantized quality control (prospective)

The Q4_K_M and Q6_K controls did not establish equivalent language quality
across the two development panels. In particular the warm Q6 upper bound
on panel B was 1.0100495, above 1.01. Keep those failed decisions. Faster
HARP file layouts address a different question. Do not substitute a
same-engine clock for comparison with an external runtime.

Before converting or scoring Q8: use the final conventional comparator
**llama.cpp b6000 Q8_0**, no tensor override or importance matrix, converted
locally from the already verified BF16 GGUF using the same sealed quantizer
and two threads. No new model, data or independent test examples. Record
the GGUF identity, recipe, all tensor names/shapes/types and unpadded bytes
before scoring. Reuse exactly the four-GPU-block external scorer and
pinned libraries. Do not tune offload to rescue a failure.

* Hold dynamic HARP precision and all 128 development windows fixed.
  Score exactly the 4,096 existing targets per panel under both empty KV
  and the same eight genuine preceding IDs. Compare the raw target IDs,
  not just the dimensions. Rerun no-prefix Q8 with the older independent
  scorer mode and require byte equality of all target/prediction/loss
  records between executables before accepting the warm extension.
* As for Q6, paired block bootstrap (64 windows per panel, blocks of four,
  5,000 draws, seed 620414). Require **both** one-sided 95% upper PPL ratios
  (HARP/Q8 and Q8/HARP) ≤1.01 for **all four** panel/context cells. Report
  every cell; do not pool away a failure. Native BF16 remains the original
  quality reference; external equivalence cannot repair a missed BF16 gate.
* If the joint gate passes, next test actual admission at both 224/288 and
  384/320 MiB, zero swap, and freeze a matched-history timing protocol
  before examining latency. If it fails, report the quality/size tradeoff
  without a quality-matched speed claim. This closes conventional recipe
  selection on these panels: no searching another bit mix for a pass.
  No held-out promotion on the strength of this development comparison.

## Result: three cells passed; joint equivalence was not established

RTX 4090 GPU 0 under WSL2. The offline conversion produced 169 Q8_0 and
73 F32 tensors, 1,420,496,896 payload bytes (1,422,232,448 on disk).
Identity, tensor inventory, and source/quantizer hashes were checked before
scoring. llama.cpp used four GPU decoder blocks, two CPU threads, context
128 and a 6 GiB/no-swap host allowance for **quality**, not the native
engine's tight latency budgets. The cold old/new scorer records matched
byte-for-byte. There are 8,192 distinct targets, each scored twice with
different preceding history, not 16,384 independent observations.

| Panel / preceding IDs | Native BF16 PPL | HARP PPL | Q8_0 PPL | Upper HARP/Q8 | Upper Q8/HARP | Both ≤1.01? |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A / 0 | 20.7721 | 20.8341 | 20.8582 | 1.004865 | 1.006537 | Yes |
| A / 8 | 15.8713 | 15.9435 | 15.8747 | **1.010968** | 1.001716 | No |
| B / 0 | 21.9652 | 22.1495 | 22.2480 | 1.000504 | 1.009230 | Yes |
| B / 8 | 16.6474 | 16.6422 | 16.6451 | 1.003374 | 1.003865 | Yes |

The A/8 point difference was only +0.434% (HARP vs Q8); its one-sided
95% upper bound was +1.097%, outside the registered +1% margin. This is
not proof of inferiority; it is insufficient evidence to claim equivalence.
Do not time Q8 as an equal-quality comparator, search more conventional
recipes on these panels, or open the held-out split on this evidence.
The same-engine [layout gain](GRANITE_COALESCED.md) is independent.

Archive: `progressive-1/external-granite-v1/q8-quality-v1`;
[SHA-256 ledger](evidence/granite-q8.sha256). To replay without weights,
run `PYTHONPATH=src:scripts python scripts/granite_q8_control.py audit Q8_DIR PAST8_DIR docs/evidence/granite-past8.sha256 IDENTITY_SHA SCORES_SHA`
using the two ledger entries. WSL and Mac independently produced the
identical quality report from the sealed records.
