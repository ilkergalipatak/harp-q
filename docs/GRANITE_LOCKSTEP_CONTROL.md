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

## Result: sharing helps even at the same request schedule

All four detailed qualifications and eight measured scopes passed on
WSL2/ext4, RTX 4090 GPU 0, driver 610.88, CUDA 12.9/SM89, GCC 12.
Same frozen pair 0 and full 24-layer Granite as the initial pilot. No
timed warm-up. No other GPU, cold startup, network or active KV paging.
Each arm generated 16 IDs/lane/order, with bit-identical vocabulary scores
and ordered routes relative to independent single-request decoding.

| Host / tracked-device MiB | Token/s, separate → shared | Ratio, forward / reverse | Mean TTFT, s | Mean ITL / p95 ITL, ms |
|---|---:|---:|---:|---:|
| 224 / 288 | 2.211 → 2.555 (+15.52%) | 1.155 / 1.155 | 7.229 → 6.203 | 483 / 519 → 421 / 485 |
| 384 / 320 | 2.528 → 2.851 (+12.78%) | 1.113 / 1.142 | 6.327 → 5.625 | 422 / 473 → 373 / 405 |

Per request-pair and order, tight expert file bytes were 15,190,720,512
→ 13,217,038,336; H2D 15,106,277,376 → 12,812,746,752. Wide file:
12,818,153,472 → 11,357,618,176; H2D: 14,106,918,912 → 12,140,544,000.
Guest read counters equaled the native expert file counts in every clock.
Maximum measured cgroup host / tracked-device bytes were 196,063,232 /
292,415,616 and 257,437,696 / 323,086,464; no swap. These are not
claims about physical NAND bytes or an entire-client VRAM limit.

Because both arms used the same two-lane schedule, removing serial queue
wait cannot explain this contrast. Coalescing acquisition and reusing
dequantization helped here; the experiment does **not** separate those
two effects. ITL can fall **versus unshared lockstep** yet increase
**versus normal serial service**: the baselines are different. Do not
subtract or add the two experiments' percentages, or treat pair 0 as a
validation cohort. This is not language-quality evidence.

WSL `context32-v1/lockstep-control.ujElRe`, worker `ac196d8`,
order auditor `707b3bd`. Reproduce the two offline builds and run
`scripts/run_granite_lockstep.sh ROOT FRESH_STUDY PYTHON`; replay
`scripts/audit_granite_live_clock.py STUDY QUAL_SHA CLOCK_SHA --lockstep`.
[Result and archive hashes](evidence/granite-lockstep.sha256).
The strict order audit returned the same bytes on WSL and Mac. WSL:
1,187 Python tests passed; Mac: 1,187 cases with 30 explicit platform skips.
