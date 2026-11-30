# Conventional Granite Q4_K_M under verified file pressure

Registered before converting the existing BF16 GGUF or reading Q4 scores.
No new weights/data; use llama.cpp b6000's unmodified Q4_K_M recipe, two
threads, no importance matrix or tensor overrides, single GPU 0, four
decoder blocks offloaded. This is an external control, not a new HARP-Q
policy. Keep both development panels and both seven-ID histories fixed.

1. Verify the previous BF16 model, quantizer and scorer hashes. Seal the
   resulting GGUF; record parameter types and tensor payload sizes. Compare
   teacher-forced next-token loss on all 4,096 targets/panel with native
   BF16 and existing dynamic HARP-Q. Report paired one-sided 95% upper
   PPL ratios in both directions versus HARP-Q; call quality *equivalent*
   only if both upper bounds are at most 1.01 on **each** panel. Full score
   rows on the two short histories qualify coverage but not equivalence.
2. Compare the same quantized model at two limits: host 6 GiB/no swap +
   640 MiB engine allocations, and host 384 MiB/no swap + 320 MiB engine
   allocations. Four GPU blocks in both; do not change layer count to
   rescue a failed run. Require the weight tensor payload (not padded file
   size) to exceed the **sum** of both limits for the pressure cell.
3. Each measured worker owns first touch of a separately identified, private
   ext4 backing file. Verify file identity, evict experiment data only, use
   mincore to check *zero* resident model pages before the run. No in-worker
   model rehash after eviction. Observe cgroup file/anon, major faults,
   refaults and kernel read bytes, cold startup and warm decode separately.
   Compare all timed scores to the same quantized engine's untimed fixed
   scores. Use separate fresh workers in roomy/tight/tight/roomy order.
   Report each period and do not interpret guest reads as physical NAND.
4. A failed allocation or cgroup OOM is an admission result, not latency.
   If a cell fails, retain its receipts; do not pool it or change thresholds.
   Without a verified HARP-Q worker at the same budgets, no matched-pressure
   HARP-Q win. Do not open the independent Granite panel.
