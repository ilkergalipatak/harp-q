# Granite group32 RTN-anchor: frozen mixed-prefix comparison

Before mixed scores: use only existing development panels A and B (4,096
targets each), natural BF16 routers, deterministic expert reductions,
GPU 0. Compare all W4, W6, W8 with standalone signed group32 RTN4/6/8
and two mixed policies. Both mixed policies refine the input AND output
of exactly two of the eight live experts from W6 to W8. Dynamic uses native
top two; static uses top-two frequencies at each layer under this new W6
on the **other** panel, ties by expert ID. Seal both fits first. Same upper
one-sided 95% four-window block bootstrap (5,000 draws, seed 620414).
On **each** panel require dynamic/static and dynamic/W6 upper ratios <1,
and dynamic/BF16 <=1.01 to open a new held-out mixed quality panel.
Do not alter quota, thresholds or reference decoding after seeing scores.
Record failures individually. No held-out panel for a failed policy.

Separately qualify a versioned experimental disk format and the genuine
selected-only path: 4 KiB frames, verified identity/ancestry/CRC32C/SHA-256,
missing suffix fallback, no legacy reinterpretation. Dense and physical
arms use separate mounts; compare both greedy prompts' complete logits,
ordered routes, actual depths and byte counts. This is not a speed test.

## Result: equal-byte improvement on both development panels; no promotion

RTX 4090 GPU 0, deterministic PyTorch, full 24-layer IBM Granite MoE,
batch 1, 64 non-overlapping 65-ID windows per panel (64 targets per window).
These are two **development** samples, not independent publication tests.
Each fixed-priority policy was fit on the other panel only.

| Expert weights / policy | A PPL | B PPL |
| --- | ---: | ---: |
| Original BF16 | 20.7721 | 21.9652 |
| Standalone RTN4 / g32 | 23.1495 | 24.8330 |
| Progressive W4 | 24.2130 | 26.2363 |
| Standalone RTN6 / g32 | 21.4828 | 22.4727 |
| Progressive W6 | 22.1388 | 23.3081 |
| W6 + W8 for two, static frequency | 22.1730 | 23.3748 |
| W6 + W8 for two, current gate rank | **20.8341** | **22.1495** |
| All W8 = standalone RTN8 / g32 | 20.7628 | 22.0649 |

Dynamic vs equal-byte static PPL fell 6.04% / 5.24% (one-sided upper
changes −5.17% / −4.17%). Vs all W6: −5.89% / −4.97% (upper −5.10% /
−3.93%). Vs BF16: +0.298% / +0.839% (upper **+0.737% / +1.139%**).
Panel B missed the registered limit. **Do not open a new held-out panel**
for this policy, broaden the margin, or advertise BF16-equivalent quality.
The absolute RTN4 and RTN6 controls also beat the corresponding standalone
prefixes: nesting has a measurable quality cost here.

## Physical qualification

Original publisher weights and data [pins](GRANITE_DEMAND.md) unchanged.
Experimental `HQRG3201` manifest
`6847d2df20667fbb332b18648aa7ca68e4deba4e94f2aca0457ca416af99e75f`;
6,144 stage files, 1,484,783,616 B expert bank. O_DIRECT on WSL2 ext4,
driver 610.88, PyTorch 2.7.1+cu126, 6 GiB host cgroup, no swap, no network.
Physical workers had only the stripped shared core, authenticated packs and
calibration metadata. No original expert tensors, numerical oracle, or
persistent expert payload cache; shared parameters (126,665,728),
activations and active KV on GPU. Only the eight routed experts out of
32 per layer were read; six got W6, two W8 on both projections.
Every simulated absence used separate fixture mounts, not deleted source
files. At the first/last layer/expert both projections passed all four
weight-bit and dot-product checks, including fallback to W4 without stages 3/4.

Each policy: two prompts, four freely generated tokens per prompt, 14
one-token forwards including prompt ingestion. All **688,128** score values,
routes, applied depths and generated IDs matched its separate dense
oracle. All **5,376** matrix read requests were individually replayed.
Exactly **291 MiB file / 252 MiB compact H2D per forward** for both
policies. File bytes are guest reads, not NAND telemetry. No latency,
maximum-VRAM or serving claim follows from this measurement.

Reproduce quality via `scripts/granite_rtn_mixed.py`, pack via
`scripts/prepare_granite_rtn_wire.py`, physical via
`scripts/granite_rtn_stream.py`. CPU audit on either host:
`PYTHONPATH=src:scripts python scripts/audit_granite_rtn_mixed.py PROGRESSIVE_1`.
[Receipt SHA-256s](evidence/granite-rtn-mixed.sha256) bind all arms,
fallback, scores and routes; original arrays outside Git. WSL audit SHA-256
`74867c1d44184e308228614516311e41fb0912ac07a3f1fecc3461bc05757abc`;
Mac reproduced all counts/decisions; three floating summary values differed
by at most 3.56e−15. No new model or benchmark data was acquired.

## Separate preregistered runtime question

Do not change these weights, ranks, quota, or precision semantics. On
the two already sealed 7-ID histories, compare this codec's dynamic arm
with **its own** all-W8 loader, not the legacy timing result. Use the
[same ABBA clock and 10% joint mean/p95 rule](GRANITE_SELECTED_CLOCK.md),
two independent dense logit oracles, one GPU, zero payload retention,
measured 24 decode latencies per arm per request. No clock-based rescue
of a failed quality gate; no fresh held-out data. Runtime controls mount
neither original experts nor oracle scores.

### Next systems screen: retained packets, unchanged precision

Before cache replay: do not retune the failed quality policy. Keep the
dynamic two high experts and their exact scores. Replay its existing
two development traces, resetting residency at each 64-position window.
The simulation admits whole compact W6 input+output bundles lazily on
their first routed request. Keep two or four designated experts per
layer in GPU slots; keep four or eight **different** experts respectively
in RAM. No evictions, no preload, no RAM copy of GPU hits; always read
and upload the last W8 suffix for the selected two. Calibrate the fixed
placement on the **opposite** panel's all-eight activation frequencies;
tie by ID. Compare zero cache and a capacity-matched seeded ID permutation
(seed 620417). Require strictly lower logical file AND H2D bytes than
both controls, at both budgets on both panels, before proposing actual
timed cache experiments. Count cold first touches. This is a teacher-forced
trace estimate, not observed guest I/O, CUDA traffic, VRAM usage or latency.
