# Granite: prospective 16-prompt native cache replication

Freeze before looking at new model scores, routing, occupancy or time. No
downloads or WikiText test data. Use the same Granite tokenizer, WikiText
train parquet, placement exported from development B, always-refine weights,
seven-position decoder, native binary and 384/320 MiB limits as the
[two-history pilot](GRANITE_NATIVE_CACHE.md). No placement retuning.

Divide the publisher-tokenized train stream into 16 equal consecutive
strata. With seed 620419, sample one distinct four-ID span per stratum;
exclude tokenizer specials, previous pilot four-grams and all four-grams
in the two past-8 development panels, including repeated text at other
locations. No content, uncertainty or route filter. Seal the prompts first.
A publisher-weight dense quantized worker then appends three genuine greedy
IDs to each and seals full score hashes and ordered routes for all seven
positions. The audited native process receives only token IDs, never scores
or routes. Two legacy histories are unscored warm-ups at the beginning of
each eight-prompt wave; clear KV and expert cache per request.

Qualify zero on **all** prompts against the dense oracle before timing.
Also check frequency and seeded controls: require exact full logits and
routes plus per-projection prefix, source, file and H2D replay. Require
frequency to beat both controls on panel file and H2D totals and on both
metrics for at least 12/16 individual prompts. Report failures; never
replace a prompt. On parity failure, diagnose the zero path, compare cache
independently if useful, and keep the clock closed until corrected.

Clock only if qualified: four fixed periods zero/frequency/frequency/zero,
both waves per period; reverse wave and measured prompt order on odd
periods. Last three positions, two periods per arm: 96 decode intervals per
arm, **16 independent sampling units**, not 96 independent prompts. Require
pooled mean and p95 ratios ≤0.90, at least 12/16 prompt mean wins, and a
paired 5,000-draw prompt bootstrap upper 95% mean ratio <1 (seed 620420).
This is an in-engine workload replication, not a language-quality test or
external throughput claim.

## Frozen sample and numerical admission

Registration commit `8406201` precedes the first new forward. No prompt
was dropped or replaced. Ubuntu/WSL2 ext4, RTX 4090 GPU 0, driver 610.88,
CUDA 12.9/SM89; same group-32 nested RTN expert pack as the previous pilot,
BF16 shared weights and active GPU KV. Dense oracle: publisher safetensors,
PyTorch eager deterministic BF16, batch one in a separate roomy process.
It greedily extended the four-ID prompts before the native replay. Native
workers received ID-only histories, never expected layer states, routes or
scores. The two older warm-up requests are excluded from all panel totals.

**The old binary did not generalize exactly.** On 112 positions of the new
workload it matched 83 complete score rows, 111 argmaxes and 2,607/2,688
ordered layer routes (2,669 matching unordered expert sets). Six requests
had a divergent score row. In independent instrumented repeats the first
different BF16 component on all six was in an input or post-attention
RMS normalization, upstream of subsequent expert routing. Both old
warm-up histories still matched. The old kernel aggregated strided squares
and halved all the way to one lane. For this shape the reference reduces
four contiguous values per lane, then halves to a warp and merges adjacent
subtrees. On two seeded synthetic panels the old FP32 means differed on
626/2,048 and 678/2,048 rows; the corrected order differed on **zero**.
This implementation fix was informed by the observed failure. Do not
describe the repaired kernel's numerical result as blind first-pass parity.
No weight, prompt, cache map, precision policy or acceptance threshold changed.

**Requalification.** With the corrected native binary, zero, frequency
and capacity-matched seeded all reproduced 112/112 full score rows
(5,505,024 float32 values) and 2,688/2,688 ordered layer routes per arm.
The independent replay confirmed all 43,008 expert projection fetches per
arm, including the actual prior source tier and H2D payload. First touches
pay full price; no expert preloading or active-KV SSD writes. At the two
qualification waves' maxima the frequency worker used 305.23 MiB engine
allocations and 243.96 MiB host group memory, below the 320/384 MiB limits
with no swap. These are not whole-card VRAM numbers.

| Placement | Expert file MiB across 16 requests | Expert H2D MiB | File / H2D MiB per decode step |
| --- | ---: | ---: | ---: |
| Zero | 32,592.00 | 28,224.00 | 291.00 / 252.00 |
| Seeded, two GPU and four RAM slots per layer | 28,968.09 | 27,274.59 | 245.09 / 239.23 |
| Frequency, same slot limits | 25,278.09 | 25,367.25 | 204.19 / 218.31 |

Frequency beat both controls on file and H2D bytes on **16/16** requests.
Across all seven positions per request the reductions vs zero were 22.44%
and 10.12%. File bytes are framed guest ext4 reads, not physical NAND;
the guest read counters agreed with the expected bill in all six qualification
workers. H2D counts compact expert bytes only; shared-bank startup is excluded.

## Registered clock: passed

Same GPU, binary and precision; batch one. Each of the four ABBA periods
used two fresh workers. Each worker first executed two unscored histories,
then eight measured requests. KV and expert retention started empty at
each request; the OS, driver and storage device were not cold-booted.
Time covers the three continuation forwards, including synchronized score
copy, packet handling and trace work; excludes process/model startup.

| Expert retention | Mean ms/token | P95 ms/token | Two period means, ms/token |
| --- | ---: | ---: | ---: |
| None (A) | 717.33 | 731.94 | 717.71 / 716.94 |
| Frequency (B) | 541.17 | 579.96 | 541.26 / 541.09 |

Mean latency fell **24.56%**, p95 **20.76%**. All 16 paired prompt means
improved; their individual B/A ratios ranged from 0.707 to 0.804. The
one-sided 95% prompt-bootstrap upper bound for the mean ratio was **0.7660**
(point estimate 0.7544). Both registered 0.90 thresholds passed. This is
96 token intervals per arm but only 16 prompts. All 448 measured forward
score rows and ordered routes across the four periods matched the oracle,
and per-request byte bills repeated qualification exactly. The highest
clock-worker host peak was 243.89 MiB (rounded up); peak engine device
allocation was 305.23 MiB. No external engine was timed.

**Reproduction.** WSL archive `progressive-1/native-granite-v1/workload16-v1`,
with the sibling sealed placement archive; [digest ledger](evidence/granite-workload16.sha256).
`granite_workload_freeze.py` seals the corpus sample,
`granite_workload_oracle.py` produces independent targets, and
`granite_workload_boundaries.py` diagnoses the archived negative control.
The native supervisor accepts the sealed token stream via `--histories`,
`--history-sha`, `--slots` and `--pairs 5`. Replay from the source checkout:

```sh
PYTHONPATH=src:scripts python scripts/granite_workload_report.py "$WORKLOAD16" docs/evidence/granite-workload16.sha256 --clock
```

WSL and Mac independently produced identical JSON (`15219479…46851`).
The corrected executable's legacy reset-only scores, routes and I/O trace
also reproduced their archived bytes. Linux: 1,002 Python tests passed.
Mac: 975 passed, 27 platform skips; native CPU: 13 passed, 20 platform
skips. Mac checks are not NVIDIA measurements.

This replicates a **same-engine**, single-budget gain on short requests
from one development corpus. It is not held-out language-quality evidence,
a long-context/serving p95, physical NAND traffic or a win against llama.cpp.
The next test has a [separately registered, tighter budget](GRANITE_SECOND_BUDGET.md).
