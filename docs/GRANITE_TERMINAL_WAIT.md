# Is terminal expert refinement actually waiting on storage?

Protocol frozen before profiling. The [gap experiment](GRANITE_LIVE_SUFFIX_GAP.md)
proved that two missing terminal refinements saved bytes, not time. Use
the same 16 Granite development prompts, GPU 0, native intact extent path,
GPU KV, 384 MiB host/no swap and 320 MiB tracked device. Pairs 0–7,
in order; the two pilot prompts qualify the instrument; the other 14
provide the descriptive result. No new weights/data or precision policy.

For each self-fed position 16–31 instrument only the four terminal W8
expert reads (two ranked experts × two projections). Bracket open through
close, with separate timestamps immediately around the successful O_DIRECT
pread. Nonblocking queries to the single worker CUDA stream before/after
the outer interval; no explicit sync and no device event inside the read.
If idle at entry, the worker submitted no GPU work over that interval;
this is **worker stream** inactivity, not whole-card utilization. If busy
at entry, do not impute how much work overlapped. A mixed W6+W8 read
is not a suffix-only wait. All scores, ordered routes, input histories,
cache tiers and projection bills must match the sealed intact workers.

Primary: at original gap positions 17–18, ratio of summed **all W8-bearing
file spans** to summed token time, per prompt; explicitly separate
pure-suffix spans that start with an idle stream. Taking the entire mixed
span as avoidable is deliberately optimistic. If the median upper charge
across the 14 prompts is below 1%, do not promote an omission latency
trial on this path. Independently report max, not just the median.
Across all 224 decode steps report the number over a frozen diagnostic
deadline, and how many would cross back even if all four file spans
disappeared and nothing else changed. Deadline = nearest-rank p95 of the
32 original intact pilot decode steps (451,380,519 ns); not a customer
SLA. This is a fixed-trace accounting bound, **not** a clock comparison,
guarantee about alternative dispatch, H2D time or physical NAND latency.

## Observed on the Windows/WSL2 RTX 4090

**Do not advance terminal omission as a storage-latency optimization.**
The 14 replication prompts had a median optimistic charge of **0.297%**
at the two registered gap positions (range **0.180–0.370%**): even the
largest was below the 1% median gate. The two qualification prompts
were 0.242% and 0.327%, excluded from these numbers.

Across all 224 replication decode steps, 896 terminal W8-bearing reads
accounted for 249.90 ms of 95,706.48 ms of token time (0.261%); 242.17 ms
was inside pread. Only 430 calls read a suffix alone. At entry the
worker stream was ready on 77 calls; 53 were pure-suffix reads totalling
11.72 ms (0.0122% of token time). On 463 calls the stream was pending at
entry and ready at exit; its completion instant within those calls is
unknown. On 356 calls work was still pending at exit. These observations
do not measure all-device idle, storage service at the flash, or the
non-I/O cost of refinement. Forty-five steps exceeded the 451.381-ms
diagnostic deadline. Even removing the *entire* four observed spans
from each step would move only five of those 45 below or onto it.
None is a measured rescue or a recommendation to skip an expert.

Every full score word, ordered router choice, consumed ID and transfer
receipt of all 16 requests reproduced the original intact native worker.
Eight new isolated scopes on the same boot, no OOM/swap, max host
265,953,280 B and max tracked device 321,282,160 B. GPU 0, driver
610.88, CUDA toolkit 12.9.86, SM89, GCC 12, WSL ext4. One diagnostic
pass per prompt; positions 0–15 prefill (no interval samples), 16–31
self-fed; no additional warm-up or latency benchmark. This says
nothing about accumulating stalls over many layers or the asynchronous
paired reader. Default CUDA builds contain no stream queries or tracing.

Reproduce with the previous serial gap worker options plus
`-DHARPQ_GRANITE_TERMINAL_WAIT=ON`. Run
`run_granite_gap.py ROOT NATIVE_STUDY STUDY EXE_SHA intact --pair I`
for I=0..7 using fresh directories, then `audit_granite_wait.py STUDY
ORIGINAL_SELF_FEED_ROOT FREQUENCY2_SLOTS EXE_SHA` with
`PYTHONPATH=src:scripts`. WSL and Mac independently produced
`73c4a7a2ab2039727ad95a9f8c5042fedf12ddc6a4cbc3948e3fd6c5d9f02d48`.
WSL: `granite-gap-wait-v1`; Mac raw mirror: `build/granite-wait-evidence-v1`.
See the [worker and report seals](evidence/granite-terminal-wait.sha256).
