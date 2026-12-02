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

## Result: overlap helps most when the mandatory parent also needs disk

| Mean host-span ms/token (diagnostic row 0 only) | 4 GiB | 2 GiB |
|---|---:|---:|
| Direct optional extent acquisition including file/open/accounting/copy | 468 | 436 |
| Optional digest/chain validation and host compaction | 637 | 610 |
| Mandatory parent raw file read / SHA / remaining reader work | 0 / 0 / 0 | 288 / 685 / 122 |
| Mandatory host staging and other parent acquire work | 167 | 33 |
| Parent / optional H2D spans | 647 / 162 | 643 / 156 |
| Packed projections / other graph and control | 247 / 181 | 189 / 106 |

These are exclusive **host-observed** spans in three diagnostic decode steps,
not raw PCIe bandwidth or kernel-only CUDA times. Upload/projection calls were
fenced; parent read and hash are exclusive builtin time inside the parent
reader. The table does not predict the non-profiled wall clock by subtraction.

| Prompt / cap | Serial mean / p95 ms | Down-ahead mean / p95 ms | Reduction mean / p95 |
|---|---:|---:|---:|
| 0 / 4 GiB | 2,110 / 2,127 | 1,954 / 1,977 | 7.41% / 7.07% |
| 32 / 4 GiB | 2,112 / 2,138 | 1,953 / 1,971 | 7.54% / 7.82% |
| 0 / 2 GiB | 3,060 / 3,077 | 2,631 / 2,648 | 14.00% / 13.94% |
| 32 / 2 GiB | 3,059 / 3,070 | 2,626 / 2,652 | 14.18% / 13.64% |

The main thread's parent acquisition actually overlapped the child reader by
185.0 / 185.4 ms per token at 4 GiB and 497.8 / 497.1 ms at 2 GiB (rows
0 / 32). At 4 GiB all 96 FFN parents come from RAM; at 2 GiB 84 of them
also require direct reads and authentication. No extra bytes were fetched:
422,060,032 / 2,174,558,208 guest B/warm token at 4/2 GiB; 2,495,462,400
weight+row H2D B plus 7,168 lookup bytes under either cap. CPU and GPU parent
stages grew from 32,116,224 to 33,030,144 B each using existing slack; weight
pools stayed identical and measured CUDA reservation was **1,652,555,776 B**
in all eight workers. The optimization is opt-in research code; **do not
promote as default**: both wide-budget runs missed the registered 10% gate.

All 27 score vectors and 12 emitted tokens per prompt were bit-identical
across the uninstrumented arms and budgets. The no-KV dense oracle on the
same consumed histories agreed on every emitted ID and all 1,728 distinct
layer-position group choices. Maximum relative logit L2 <6.0e−6, maximum
absolute next-token NLL difference <1.44e−5 nat. These are implementation
checks, not external language-quality measurements. Already-admitted groups
accounted for 96.0% / 95.1% of selected group reads on the post-prefill
steps of rows 0 / 32; this motivates testing lower validation overhead, not
trusting an inode or omitting a checksum.

**Reproduce:** same hardware, drivers, kernels, caps, timing boundaries and
prompt files as [the live gate](MISTRAL_LIVE_FUNDED.md). WSL study
`mistral-funded-cost-v1`, source checkpoint `455383c`. Use
`run_live_funded_wsl.sh ROOT STUDY ROW GiB RUN clock|plain|ahead`; warm-up is
16 single-position prefill forwards, no discarded decode positions. The
auditor checks the full scores, guest/application charges, route receipts,
scope and measured overlap. These are two development prompts with one
request per arm/cell; neither a population confidence interval nor a new
comparison to llama.cpp. Run `scripts/audit_funded_cost.py STUDY PRIOR_LIVE`
with `PYTHONPATH=src` to replay offline.
