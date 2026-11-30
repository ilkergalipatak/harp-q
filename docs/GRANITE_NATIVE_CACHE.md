# Granite: exact prefix reuse inside the native 384/320 MiB decoder

Registered before native measurements. Use the same native always-refine
model, GPU 0, two seven-ID histories, initial empty KV, and existing
development-B frequency and seeded rankings as the earlier
[PyTorch placement](GRANITE_RTN_CACHE.md). No new data, training, weights,
precision decisions, or held-out evaluation. The [reset-only policy](GRANITE_RESET.md)
is not a control. Fresh 384 MiB host/no-swap scope and 320 MiB engine guard.

Qualify zero, frequency (two GPU and four RAM experts per layer), and
capacity-matched seeded placement. Slots are filled **only on demand** and
cleared at each request. Retain only the first three authenticated stages
of each projection, never the fourth stage or a hydrated matrix. Compare all
full-vocabulary scores, ordered routes, per-projection prior tier, file and
H2D bytes, actual retained payload and guest read counters to sealed
independent evidence. Each request must use less file and H2D traffic than
both controls before timing. Report full startup exclusion and direct
guest-file vs physical SSD distinction.

If qualified, run four sequential, fresh workers in zero/frequency/frequency/zero
order. In each, one untimed pair then four measured pairs; alternate request
order. Clear expert slots and KV even for immediately repeated requests.
Audit every forward; include synchronous score copy, packet verification,
all copies/compute and identical trace emission in the native token clock;
exclude checkpoint startup. Time the final three steps only for decode,
24 samples per request per arm. Require at least 10% lower pooled mean
**and** p95 on each request and both frequency period means below both zero
period means. No inference about production p95, other GPUs, external
engines, or quality on new text.

## Result: both registered gates passed on the two fixed histories

WSL2 guest ext4, physical RTX 4090 GPU 0, driver 610.88, CUDA 12.9,
SM89/G++12, batch 1. Granite-3.1-1B-A400M-Base, 24 layers, eight routed
experts, dynamic top-two W8/remaining W6, shared tensors BF16. We never
page active KV. Seven forward positions per request (four prompt IDs plus
three decode IDs). These are fixed autoregressive histories, **not** 24
independent prompts. No precision change, new download, test split or
external engine comparison.

| Placement | Expert file MiB, two requests | Expert H2D MiB, two requests | Engine peak MiB | Host group peak MiB (qualification) |
| --- | ---: | ---: | ---: | ---: |
| Zero | 4,074.00 | 3,528.00 | 246.73 | 124.95 |
| Seeded, 2 GPU / 4 RAM per layer | 3,653.53 | 3,412.22 | 291.82 | 208.72 |
| Frequency, same slots | 3,166.97 | 3,153.84 | 304.01 | 233.67 |

At equal **limits**, not equal resident bytes, the frequency slots reduced
expert file reads by 22.26% and H2D by 10.61% against zero over both whole
requests. They beat seeded on both metrics on **each** request. Frequency
decode-only: 205.22/208.03 MiB file and 212.19/221.13 MiB H2D per step
on requests 1/2; zero: 291/252 MiB file/H2D on either. Eligible payload
caps 58.5 MiB GPU + 117 MiB RAM; observed per-request retained peaks
57.28/114.56 and 56.06/112.12 MiB. A hit still reads stage four if
selected for W8; a RAM hit must upload the base. GPU-to-GPU staging is
not H2D but its cost is included in the clock. No shared-bank startup
in the expert-file comparison. Guest read counters agreed with the file
bill to within 4 KiB per token in all seven workers; not a NAND counter.

| Request | Mean ms/token: zero → frequency | p95 ms/token: zero → frequency | Mean / p95 reductions |
| --- | ---: | ---: | ---: |
| 1 | 718.93 → 540.84 | 730.20 → 549.15 | 24.77% / 24.79% |
| 2 | 718.41 → 550.89 | 724.64 → 586.22 | 23.32% / 19.10% |

Unscored warm-up: one pair per worker. Timed repeats: four, ABBA placements;
24 decode intervals per request per arm. Zero period means were 721.06 /
716.80 ms (request 1), 720.47 / 716.34 (request 2); frequency 540.49 /
541.19 and 549.46 / 552.32. Both frequency period means beat both zero
period means on each request. The highest timed host peak was 244.49 MiB;
device cap refers to engine allocations, **not** total board VRAM. Kernel
and process initialization are outside the timed forwards; request-local
caches start empty, but the host, drive and driver are not cold-booted.

**Correctness.** All 42 qualification and 280 clock-worker forward rows
(49,152 scores each) matched the sealed quantized reference exactly.
All ordered routes and each projection's expert, depth, source tier, file
and H2D byte count matched chronological replay. The audit includes the warm-up.
Both corrected-source cache and legacy-default paths reproduced their
respective complete score, route and I/O trace hashes. A separate real-frame
reader control checks that a W8 first fill retains the same W6 parent as
a W6 first fill, split and full reads reconstruct identical bytes, an
absent fourth stage falls back to W6 and a wrong cached parent is rejected.

**Replay.** WSL archive `progressive-1/native-granite-v1/small-cache-v1`,
with the original sibling study archives; [SHA-256 ledger](evidence/granite-native-cache.sha256).
`freeze_granite_native_slots.py` exports placements from the pinned B fit.
Run the native supervisor with `--slots MAP --pairs 1` for qualification or
`--pairs 5` for timing; it sees only the executable, fixed IDs, shared
weights, packet inventory, pack, map and an empty output directory from
the study. No expected score/route or publisher shard is mounted.

```sh
PYTHONPATH=src:scripts python scripts/audit_granite_native_cache.py "$NATIVE_CACHE" docs/evidence/granite-native-cache.sha256 --clock
```

The Mac and WSL produced byte-identical qualification and clock JSON reports;
Linux: 998 Python tests passed; Mac: 971 passed, 27 explicit skips; native
CPU: 13 passed, 20 platform skips. The two short histories establish
mechanism and a matched within-engine latency benefit, not superiority to
llama.cpp, BF16 quality equivalence, or production-serving p95. Next: freeze
new prompts without routing/clock access and repeat before generalizing.
