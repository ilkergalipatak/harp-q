# One selected expert ahead, batch one

Registered follow-up to the [certified read profile](GRANITE_CERT_PHASES.md).
Keep the W6/W8 decoder, weights, maps, O_DIRECT file layout and frame table
unchanged. A single background host reader stages at most the next expert
in the current layer's already known sorted top eight. No lookup into a
later layer/token, no additional retained experts or device allocations.
Read the full requested prefix on miss, only the suffix on held W6→W8,
and nothing on a held W6 hit. The main thread checks the actual identity,
prefix, certificate and dependency before use. No silent synchronous retry.

Run direct file controls for all prefixes, suffix, missing/short/corrupt
and wrong-identity packets in a private fixture. Then run a fresh
read-ahead qualification at both 224/288 and 384/320 MiB (host/tracked
device, no swap) on the same single-request certified wave 0 as the
profile. Verify exact score, route, input, body traffic, actual open/read/
offset counts and no device growth against the archived real worker,
including each layer's selected experts. Require actual asynchronous
submissions and consumptions, equal to the independently counted eligible
nonfirst experts. Within each pair of projections, do not count two reads.

Only then time *the same new binary*, baseline serial vs lookahead, in
eight separate processes: tight ABBA, wide BAAB, A=serial, B=lookahead.
Each wave starts at cold expert cache per request with two warm-ups and
eight measured original requests in unchanged order. Primary outcome:
mean and p95 time of positions 16–31 (128 continuation calls per period).
Report time ratios for the two neighboring opposite-arm pairs and paired
per-prompt mean wins. Internal pilot speed gate: at both caps the pooled
mean and p95 ratios must each be ≤0.95, both adjacent mean ratios <1 and
at least six of eight prompt means improved. Keep failed admissions,
partial periods and negative results. No speed inference from a profile,
fixture or overlapping submission count; no external engine or new
quality panel. CPU/Mac tests do not time NVIDIA.

Before inspecting the clock results, freeze a secondary robustness check:
resample **eight prompts**, keeping both temporal repeats and all sixteen
continuation steps together. Compute the one-sided 95th percentile of
5,000 paired bootstrap mean ratios (NumPy PCG64, seed 620451), the
leave-one-prompt-out ratio range, and cgroup peak/max-event counts per
physical period. A max event is a memory-limit encounter, not swap, OOM,
or a measurement of time spent reclaiming. Do not change the primary
decision using this diagnostic. If both primary gates pass, repeat the
unchanged test on the remaining eight systems prompts (certified wave 1)
in separate scopes; otherwise retain the negative result and examine
where the hoped-for overlap was lost. Neither wave tests language quality.

### What actually runs

One persistent host thread calls blocking Linux `pread` on an `O_DIRECT`
expert file while the main thread validates, assembles and uses the
current expert. This is not io_uring, direct SSD-to-GPU access, or a claim
that H2D copies have become asynchronous. The next expert is one of this
layer's eight actual router outputs; the two highest-ranked request W8,
the others W6. On a W6 cache hit no file read is issued; on a W6→W8
upgrade only the suffix is requested. One additional aligned host slot
holds at most 1,933,312 bytes; the thread and its stack also count against
the host cgroup. No change to GPU slots, full-model residency or KV policy.

The [reader](../native/src/granite_packets.hpp) does not publish the spare
slot to the decoder until the current layer/expert/stage identity matches
and the background read completes. Normal frame and parent checks still
precede use. A malformed or corrupt packet fails; a well-formed shorter
prefix follows the original availability policy. Check the
[native integration](../native/src/granite_moe.cu), [worker](../scripts/run_granite_ahead.py)
and [independent auditor](../scripts/audit_granite_ahead.py) together.
File bytes refer to guest direct reads of expert packets; H2D bytes refer
to expert payload copies, not whole-board PCIe or physical NAND activity.

### Result: first eight scored requests

Full IBM Granite-3.1-1B-A400M-Base, 24 decoder layers, batch one, RTX 4090
GPU 0 on WSL2/ext4 (driver 610.88, CUDA 12.9, GCC 12, SM89). Two
qualifications, then eight separate timing scopes. Each period: two
unscored warm-up requests, eight scored 16-ID prompts with 16 self-fed
continuation steps apiece, empty expert cache per request. Times are
per ongoing model step: not first-token latency or API service time.

| Host / tracked GPU cap, MiB | Serial → ahead mean ms | Serial → ahead p95 ms | Mean / p95 reduction | Paired mean wins |
|---|---:|---:|---:|---:|
| 224 / 288 | 251.71 → 186.81 | 273.88 → 198.62 | 25.78% / 27.48% | 8/8 |
| 384 / 320 | 218.76 → 170.97 | 248.63 → 183.37 | 21.84% / 26.25% | 8/8 |

Both primary gates passed. The two adjacent mean ratios were
0.7391/0.7453 and 0.7832/0.7799. One-sided 95% prompt-bootstrap upper
mean ratios were 0.7448 and 0.7856; leaving any one prompt out gave
0.7410–0.7428 and 0.7802–0.7836. This tests within-panel sensitivity,
not generalization to eight independent execution environments.

For the same 128 scored continuation steps per period:

| Host cap | Actual paired file reads | Issued and consumed ahead | Expert file B, either arm | Expert H2D B, either arm |
|---|---:|---:|---:|---:|
| 224 MiB | 21,291 | 18,628 | 31,544,475,648 | 31,208,177,664 |
| 384 MiB | 18,628 | 16,254 | 26,362,871,808 | 29,164,732,416 |

All ten workers reproduced their archived certified score, input,
route, IO and range records. Tracked device peaks remained 290,611,312 /
321,282,160 B. No swap/OOM. All four tight clocks hit the host cap;
cgroup max-event counts were 121/121 serial vs 132/143 ahead. Wide
peaks were 318,709,760–321,134,592 B with zero max events. This is
*not* zero host overhead; it is a gain inside the same admitted cap.

The physical workers were built from `d0acf80`; worker orchestration
`f5313d8`, original auditor `44ec1cd`, prompt robustness `4cf8add`.
A fixture invocation first exited at argument parsing, before processing
any model data. The explicit serial and ahead commands both subsequently
passed prefix/suffix, identity and corruption controls. No measured scope
was replaced. After clocks, 1,209 WSL regression tests passed. Mac replay
reused the three independently verified identical score/route/IO files
per budget; it reproduced both qualification and final JSON byte-for-byte.
[Artifact pins](evidence/granite-read-ahead.sha256). Mac supplies no GPU timings.

Reproduction from the archived context root (`CTX`) and study (`D`):

```sh
export PYTHONPATH=src:scripts
python scripts/audit_granite_ahead.py "$CTX" "$D" "$QUAL_LEDGER_SHA"
python scripts/audit_granite_ahead.py "$CTX" "$D" "$CLOCK_LEDGER_SHA" --qual "$QUAL_JSON_SHA"
python scripts/granite_ahead_robustness.py "$CTX" "$D" "$FINAL_JSON_SHA"
```

**Secondary memory–latency comparison.** After inspecting wave 0, before
inspecting wave 1 timing values (wave 1 clocks already started), freeze a
descriptive comparison: can tight/ahead finish a continuation step sooner
than wide/serial on the *other* eight prompts? Check identical score bits
and routes across caps, strictly lower actual cgroup and tracked-device
peaks in every compared process, pooled mean and p95 ratios below one,
and all eight paired prompt means below one. Report extra file traffic,
not just the lower caps. For this comparison there are two periods per
arm but all tight periods precede wide; this is not a counterbalanced
cross-budget causal test, a universal Pareto frontier, or a change to
the registered within-cap gates. Wave 0 is exploratory for this question.

### Result: disjoint second set of eight prompts

The repeat runner (`fef5f4d`) replayed the pilot and verified that none
of the scored prompts occurred in wave 0. Same binaries, maps, precision,
warm-ups, order and gates. Both qualifications and all eight new clocks
matched the full score, route, traffic and resource controls for certified
wave 1. No downloads. The WSL user could not hard-link the original
root-owned executables; regular executable copies were byte-compared and
SHA-verified instead, before any repeat worker ran.

| Host / tracked GPU cap, MiB | Serial → ahead mean ms | Serial → ahead p95 ms | Mean / p95 reduction | Prompt wins | Adjacent mean ratios |
|---|---:|---:|---:|---:|---:|
| 224 / 288 | 252.88 → 189.77 | 273.18 → 203.21 | 24.96% / 25.61% | 8/8 | 0.7530 / 0.7479 |
| 384 / 320 | 219.94 → 173.54 | 246.94 → 187.38 | 21.10% / 24.12% | 8/8 | 0.7907 / 0.7874 |

One-sided bootstrap upper mean ratios: 0.7532 / 0.7914. Leave-one-prompt-out
ranges: 0.7496–0.7515 / 0.7881–0.7897. Per 128 continuation steps,
tight had 21,276 file reads (18,553 staged in the ahead arm),
31,870,353,408 expert file B and 31,348,752,384 expert H2D B. Wide had
18,777 reads (16,347 staged), 26,999,881,728 file B and 29,367,926,784
H2D B. Bytes were identical **within each budget**. Zero swap/OOM.
Tight reached 224 MiB (121/121 serial max events, 132/136 ahead);
wide peaks were 318,132,224–321,339,392 B with zero max events. Tracked
GPU peaks remained 277.15 / 306.40 MiB, not total GPU-client allocation.

**Smaller-ahead vs larger-serial.** On wave 0 (exploratory), tight/ahead
used less measured host/device memory and took 14.60% less mean time,
20.11% less p95, despite 19.65% more expert file bytes. On the disjoint
wave: **13.72% less mean time, 17.71% less p95**, 18.04% more file bytes;
all eight prompt means improved. Scores/routes were identical across
these budgets. Tight periods always preceded wide. Interleave budgets
in a dedicated run before attributing this crossover causally. The
*within*-budget counterbalanced result passed on 16/16 distinct prompts
at each cap. Two panels on one machine are not two hardware replications.

For wave 1 add `--pilot PRIMARY_FINAL_SHA` to both audit commands above.
For either wave use `scripts/compare_granite_ahead_caps.py CTX STUDY FINAL_SHA`
for the separate crossover. Mac independently reproduced qualification,
final, robustness and crossover digests. WSL post-study suite: 1,214
tests, no skips; Mac: 1,214 Python cases with 30 skips, 15 native cases
executed and 20 platform skips. [Repeat/post-study evidence](evidence/granite-read-ahead-repeat.sha256).
This is not proof of external-engine superiority, long-context or
held-out language quality, or [universality across families](READ_AHEAD_TRANSFER.md).
The subsequent [balanced-cap experiment](GRANITE_BALANCED_CAPS.md) resolved
the ordering question on these prompts. The [64-key component screen](GRANITE_CONTEXT64_ADMISSION.md)
separately explains why the same runtime should not yet be timed at longer contexts.
