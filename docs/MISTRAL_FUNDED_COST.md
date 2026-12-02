# Where does a live W6/23 token spend its time?

Pre-measurement protocol. Same two Mistral development prompts, WSL GPU 0,
2/4 GiB, zero swap, sealed packed model and CUDA kernels. No new downloads,
quality tuning, reserve sets or model-family promotion.

1. Profile the last three single-token forwards of row 0 at each host cap.
   Separate child direct I/O, authentication/compaction, child and parent H2D,
   parent reads/checks, and synchronized packed projections. Charge every
   nanosecond exactly once; unclassified graph/control work remains explicit.
   Fences perturb execution; **do not** use profiled timing to establish speedup.
2. If the largest actionable cost is revalidating previously authenticated
   children, test admitting a joint once per session, still hashing **every
   newly read byte** before use. No data caching, no budget increase or change
   to missing/corrupt fallback. Otherwise address the measured bottleneck.
3. Compare uninstrumented baseline and candidate, 16 prompt positions plus 11
   self-fed positions (12 greedy outputs); four row/cap cells. Run baseline then
   candidate for row 0/4 and row 32/2, reverse for row 0/2 and row 32/4.
   Require bit-identical logits, routes, per-step application read/H2D bills
   and healthy KV checks; first 19 positions must also equal the prior sealed
   native reference. Accept an internal engineering improvement only if mean
   **and** linear p95 of the 11 decode steps improve by at least 10% in all
   four cells. These are descriptive within-request percentiles, not population
   estimates. A language-quality or external speed claim requires separate gates.

**Choice after profile, before paired times.** Parent H2D cost 647/643 ms
at 4/2 GiB; child verification+compaction 637/610 ms, child direct read
468/436 ms. Tight parent SHA alone added 685 ms. No single child cache fixes
both. Test a one-layer lookahead: once the real up selector resolves, a CPU
worker validates exactly the same 23 children while the main thread acquires
that layer's already-mandatory down parent. Two disjoint packed G0 slices
fit in the existing staging budget including its 8 MiB slack; no extra
weight-cache slots, payload cache, unverified data or predictive reads.
Use per-thread child read charges to avoid double counting concurrent reads;
independently check total process and per-file bills outside the worker.
