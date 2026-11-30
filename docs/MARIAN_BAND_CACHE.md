# Marian: sentence-local residence of requested residual bands

Systems replication on the existing [WMT panel](MARIAN_WMT24.md), not
an independent language-quality sample. Register before inspecting band
reuse counts. Do not change the W4 base, W6 arithmetic, energy selector,
targeted six decoder fc2 layers, data, sentence order or stop criteria.
No downloads. Never page active KV or encoder output.

1. Replay both original physical traces, all 256 sentences: free greedy
   (17,464 steps) and teacher (18,215). Cold caches at every sentence;
   one independent cache per layer. Demand reads only, no frequency fit,
   prefetch, look-ahead or borrowing the original route at runtime.
2. Compare zero-cache with per-layer (GPU slots, host slots) = (1,2)
   and (2,4). Store the **packed** 32 KiB code band, not a dequantized
   matrix. Host is inclusive of GPU, both true LRU after every request.
   Miss in both tiers: read and authenticate exactly the selected two
   contiguous stage-2 frames (one 40 KiB direct read); admit to host and
   copy 32 KiB H2D. RAM hit: only H2D. GPU hit: neither. No D2H
   eviction; a host copy is already retained. Optional residual missing
   on disk: execute the base and do not install a valid cache tag.
3. Independently forecast events from the number of distinct bands
   between two uses in the same sentence and layer. Freeze both forecasts
   **before a physical run**. Compare source per step as well as sums.
   Report retained code bytes separately from shared model, staging,
   allocator overhead, KV, whole-process and CUDA-context memory. Narrow
   limits are 192/384 KiB GPU/host retained payload; wide 384/768 KiB.
   These are not whole-model caps and the two tiers are not disjoint.
4. Physical replay, only after Granite timing releases GPU 0: no network,
   4 GiB/no-swap host group, original free/teacher inputs, no reference
   outputs in the worker. Preallocate the bounded code arenas. Record
   the real successful reads/ranges and H2D copies at their call sites;
   require exact per-segment token IDs, capped flags, bands and (for teacher)
   target losses versus the archived physical run. Require zero D2H of
   weights and exact forecast bills. Negative controls for a missing or
   corrupted residual must not become new cache hits. No translation or
   latency improvement may be inferred from a traffic prediction.
5. For a traffic win require >=10% reduction of **both**
   fc2 residual file and H2D byte totals versus zero, on both free and
   teacher streams at each budget, with unchanged outputs. Report failures
   without changing capacities. The original static vs dynamic quality
   question, including the failed FP32 margin, is unchanged.

**Secondary comparator, fixed before replay.** A cached *static* one-band
policy needs a single cold fetch per layer per nonempty sentence, then only
GPU hits at either registered capacity. On 256 sentences this is 1,536
reads = 62,914,560 file bytes and 50,331,648 H2D bytes. This is an
analytical comparator for immutable files, not a measured static WMT system.
Report dynamic/this lower-traffic policy as well as dynamic/uncached-dynamic.
The old static quality arm was dense and had a different free-generation
length; do not claim equal bytes per translation or a Pareto victory.

## Frozen predictions, before the new physical workers

The Mac and WSL replays of the original 34 manifest/part files agreed
byte-for-byte (forecast SHA-256
`270915300c6f2bcff2239122e37c41cb351818fce8d9820f327df46ff56f1633`).
These are **predicted** savings vs uncached dynamic, not measured hits:

| Original path | Slots GPU/host | Predicted guest-file B | Predicted H2D B | Predicted reduction file / H2D | File / H2D times analytical cached static |
| --- | --- | ---: | ---: | --- | --- |
| Free | 1/2 | 2,662,154,240 | 2,654,371,840 | 37.97% / 22.69% | 42.31× / 52.74× |
| Free | 2/4 | 1,719,705,600 | 2,129,723,392 | 59.93% / 37.97% | 27.33× / 42.31× |
| Teacher | 1/2 | 2,935,480,320 | 2,833,514,496 | 34.42% / 20.88% | 46.66× / 56.30× |
| Teacher | 2/4 | 1,922,785,280 | 2,348,384,256 | 57.05% / 34.42% | 30.56× / 46.66× |

All four *forecast* thresholds pass vs uncached dynamic, yet static has
much less predicted traffic. Neither comparison measures elapsed time.
