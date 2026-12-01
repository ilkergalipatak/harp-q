# Does selected-prefix coalescing help at an identical decode schedule?

The seven-pair study compares ready-pair service with a normal serial
queue. Removing queue wait, interleaving requests, and sharing an expert's
prefix are distinct mechanisms. Test the last mechanism separately on the
original exploratory pair 0, **not** as an eighth replication pair.

Freeze two lockstep arms. Both perform each lane's embedding, attention,
router, slot-specific GEMV, mix, head and EOS decisions in the same order;
both share exactly the same non-evicting compressed weight cache, certified
reader, allocator and buffers. In the control, when an expert is common,
finish the first lane's two projections at its requested depth and then
acquire/apply the second lane's requested prefix. A W6 hit installed by the
first lane is available to the second: no forced miss. The candidate fetches
the larger requested prefix once and uses each lane's proper depth, reusing
the dequantized weight only at equal depths. This tests acquisition **and**
the associated dequantization reuse, not a pure storage-latency intervention.

Same 16-input/16-emission-or-EOS stop, warm shared bank, cold expert cache,
4090 GPU 0 only, two original caps, no additional model. First four fresh
full-trace qualifications vs independent single-request scores, routes and
expected calls/traffic. Then eight new compact clocks with both lane orders,
same ABBA/BAAB periods as the pilot, replacing serial by separate lockstep.
Report per-budget throughput, each order's throughput ratio, mean and p95
ITL, first-token time and traffic. Descriptive pilot gate: both ratios by
order >1 at each budget, with lower file and H2D totals and numerically
identical requests; no broader replication or external-speed claim.
