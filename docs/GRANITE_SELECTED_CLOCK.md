# Granite selected whole-expert residual clock (zero expert cache)

Registered after the quality/traffic screen, before timing. Compare only
existing HQRA0001 W6 + W8 on the two highest-ranked active experts to all
eight active experts at W8. Identical shared BF16 model, GPU KV state, two
sealed 7-ID input histories from the dynamic greedy run, batch 1, single
token per forward. These are matched histories, not free-running throughput.
Use a native W8 dense oracle on those same IDs; use the sealed independent
dynamic dense logits already obtained. GPU 0, WSL2 ext4, no network, 6 GiB
host cgroup, no swap, no persistent host/GPU expert-weight cache, O_DIRECT
required. Hash metadata and filesystem metadata may be warm; no NAND claim.

Four fresh workers in dynamic/W8/W8/dynamic order. Each worker runs one
unmeasured pass of both requests then four measured passes, alternating
request order. Reset KV at each request. Synchronize immediately before
and after each full forward, time wall clock including router, real packet
reads, verification, staging, H2D, weight expansion and expert computation.
No text tokenization, logits transfer or output serialization inside the
clock. Retain the existing instrumented packet decoder identically in both
arms. Audit every per-expert read depth/size and compare every logit to the
matching oracle outside the timer. Neither oracle may be mounted in a
physical worker. The first four IDs of each request are prompt ingestion;
score **only the last three** decode latencies per request (24 observations
per policy and request, no pooling across requests). Require >=10% lower
mean AND p95 on both requests; show period-level means and all failures.
This is one zero-retention implementation and two very short prompts,
not a full-serving comparison, second budget or independent quality test.

## Environment and reproduction

RTX 4090 GPU 0 (24,564 MiB reported), driver 610.88, PCIe advertised
maximum gen4 ×16; Threadripper PRO 9955WX, Linux
6.6.87.2-microsoft-standard-WSL2, guest ext4 on /dev/sdf, torch
2.7.1+cu126. Host-side NAND/cache counters were not measured. The
stripped shared BF16 core and the HQRA packet inventory are pinned in
[the pack study](GRANITE_PROGRESSIVE.md); the independent dense reference
uses [the publisher shard digests](GRANITE_DEMAND.md). Existing GPU
token activations/KV never go to SSD. Benchmarked implementation is
`scripts/granite_selected_clock.py`, registered in commit `c449a85`.

Inside isolated 6 GiB workers with `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
run period −1 with only the original assets to obtain the ordinary dense
W8 matched-history oracle. Run periods 0,1,2,3 sequentially with only
the stripped core, pack and verified CRC library. Persist per-position
counter/timer evidence. Pass those five ordered receipt digests to
`scripts/audit_granite_selected_clock.py ROOT PIN...`. The other numerical
oracle is the pre-existing sealed dynamic result; workers need no oracle
files while timed. All 224 measured and 56 warm-up physical forwards
must pass their repeat checks before making any clock comparison.

## Result: lower observed latency, registered 10% gate missed

All 224 measured and 56 warm-up forwards matched the respective dense
oracle hashes. Per token, dynamic read 273 MiB and uploaded 238.5 MiB
of experts; all-W8 read 336 MiB and uploaded 292.5 MiB. File traffic
fell **18.75%**. No partial prefix, extra expert or output divergence.

| Fixed 7-ID request | All W8 mean / p95 ms | Two W8 mean / p95 ms | Mean / p95 decrease |
| --- | ---: | ---: | ---: |
| “The library opens at” | 1,094.80 / 1,243.27 | 987.31 / 1,009.86 | 9.82% / 18.77% |
| “Water freezes when” | 1,093.36 / 1,271.63 | 986.81 / 1,016.39 | 9.74% / 20.07% |

Dynamic period means (0/3, ms): 983.95/990.68 and 975.84/997.78.
All-W8 (1/2): 1,097.38/1,092.21 and 1,111.57/1,075.14. Do not round
9.82% or 9.74% up to 10%. A gain was observed on both histories but
the four-part speed gate **failed**; 24 post-prompt samples per cell are
not a production tail-latency characterization. No competitive-engine or
second-cache-budget claim. GPU/WSL archive `progressive-1/selected-clock-v1`,
audit `61a92a201e5f6ea1cdf0eb3fa5c07a9dc22896f05e750b696e48a12d9d93af72`.
All report fields independently replayed identically on Mac.
