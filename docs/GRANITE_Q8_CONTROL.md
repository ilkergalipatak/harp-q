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
