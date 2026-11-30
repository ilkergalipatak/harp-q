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
