# Granite: second native memory-envelope experiment

Only after the 16-prompt primary study: keep its frozen IDs, greedy
histories, weights, arithmetic, frequency order, seeded order and reset
semantics. Test **224 MiB host, no swap; 288 MiB engine allocation limit**
(not total board VRAM) against the previous 384/320 envelope. At the new
limit allow only **one GPU and two RAM** W6 prefix slots per layer; no
expert preload or W8 retention. A failed allocation is an admission failure;
do not adjust the cap or replace a prompt after seeing an outcome.

First, use the existing chronological routes and authenticated geometry
to forecast traffic. Demand that the same forecast reproduces the prior
measured 2/4-slot file and H2D totals per prompt before quoting the 1/2-slot
numbers. A forecast does not establish host or device admission, physical
reads, latency, or quality against an external engine.

Then require a real, probe-enforced 288 MiB CUDA guard and fresh 224 MiB
host groups for zero, frequency and equal-slot seeded controls. Gate on all
scores, routes, prior tiers and byte counts at all positions. Reuse the
16-prompt traffic and ABBA clock thresholds unchanged. Separately report
absolute latency at both memory envelopes, not just percent improvement
over a different zero control. Run no other GPU study during timing.
This would test a second point on the *same-engine* memory/latency curve;
it cannot establish superiority over a quality-matched external runtime.

## Offline forecast after the primary clock (not a GPU result)

Inputs: the [primary study's](GRANITE_WORKLOAD16.md) 16 sealed oracle
routes (exclude the first two warm-ups), the same sealed frequency/seeded
orders and measured per-request byte bills from `final.json`. For each
request and each placement, `harpq.granite_rtn_placement.replay` with
the old 2/4 slots (zero: 0/0) first reproduced **both** measured totals
exactly on all 48 request/placement pairs. Rerunning it with 1/2 slots
(zero still 0/0), with no new model forwards, predicts:

| Placement at the tighter envelope | Expert file MiB, 16 requests | Expert H2D MiB |
| --- | ---: | ---: |
| Zero | 32,592.00 | 28,224.00 |
| Seeded | 30,849.66 | 27,773.06 |
| Frequency | 28,044.19 | 26,556.75 |

Frequency beats both controls on both predicted metrics for 16/16 requests,
but saves fewer bytes than at 2/4 slots. These were predictions, made before
physical admission; they are not themselves an I/O or timing measurement.

## Running a physical wave

The narrow executable is explicit: build target `harpq_granite_full` with
`HARPQ_ENABLE_CUDA=ON`, `HARPQ_GRANITE_TIGHT_FULL=ON`, architecture 89,
CUDA 12.9 and G++ 12 (Release). Default builds keep 320 MiB. Pin the
binary before the runs. Use `freeze_granite_native_slots.py RANKS MAPDIR
--width 1` to export zero/frequency1/seeded1 from the same sealed fit.

Below, `R` is the private WSL preflight workspace, `GN` the native study,
`TB=$GN/tight16-v1`, `PACK` the existing authenticated HQRG stage
directory, and `SCRIPT` the absolute path to `granite_native_period.py`.
`EXE`, `PIN`, `SLOTS`, `IDS`, `ID_SHA` and `OUT` are the pinned binary
and digest, selected map, sealed ID stream and digest, and a **fresh**
worker output directory. Select only the recorded GPU UUID via
`CUDA_VISIBLE_DEVICES` and the same WSL CUDA libraries via `LD_LIBRARY_PATH`.

```sh
systemd-run --user --quiet --scope -p MemoryMax=224M -p MemorySwapMax=0 -- \
  bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$R" \
  --ro-bind "$R/lib" "$R/lib" --ro-bind "$EXE" "$EXE" --ro-bind "$SCRIPT" "$SCRIPT" \
  --ro-bind "$GN/capture/inventory.txt" "$GN/capture/inventory.txt" \
  --ro-bind "$GN/full-v1/shared" "$GN/full-v1/shared" --ro-bind "$PACK" "$PACK" \
  --ro-bind "$SLOTS" "$SLOTS" --ro-bind "$IDS" "$IDS" --bind "$OUT" "$OUT" \
  --chdir "$OUT" --tmpfs /tmp --setenv TMPDIR /tmp --setenv PYTHONPATH "" \
  /usr/bin/python3 "$SCRIPT" "$EXE" "$GN/capture" "$PACK" "$OUT" "$PIN" \
  --shared "$GN/full-v1/shared" --slots "$SLOTS" --pairs 5 \
  --histories "$IDS" --history-sha "$ID_SHA" --host 224
```

Qualification: two waves per map, order 0/1, normal ID order. Then clock
zero/frequency1/frequency1/zero, reversing both waves and measured ID
order in odd periods. The two older warm-ups always remain first in each
wave. No scored oracle, route trace or publisher weight shard is mounted.

## Physical admission and traffic (GPU 0)

WSL2/ext4, RTX 4090, driver 610.88. Full 24-layer Granite-3.1-1B-A400M-Base,
batch one, four input IDs followed by three greedy continuation IDs. Same
quantized weights and router policy as the wider budget. Each isolated
worker proved its 224 MiB cgroup and zero swap. Its CUDA guard admitted
180 MiB, rejected two deliberate over-budget requests and reset its
accounting before loading the model. Giving the correct tight binary the
old 2-GPU/4-RAM map failed with `cache placement quota`, before any logits.

In two qualification waves per placement, the three arms **physically**
reproduced every entry of the forecast table and both byte bills on each
individual prompt. Frequency beat both zero and seeded on file and H2D
bytes on 16/16 requests. Relative to zero, the narrower cache saved
**13.95% expert file bytes and 5.91% expert H2D bytes**, vs 22.44%/10.12%
at the wider budget. These totals cover all seven positions and exclude
the two older warm-ups. They are guest file bytes, not physical NAND.

Each arm matched all 112 complete quantized-reference score rows (5,505,024
float32 logits), all 2,688 ordered routes and all 43,008 projection
fetches. The narrow frequency worker's peak engine allocation was
275.98 MiB, not total board VRAM. Active KV stayed on GPU; retained
prefixes filled only on a real expert request.

## Clock at both budgets

| Host / engine cap (MiB) | Zero mean / p95 (ms/token) | Frequency mean / p95 (ms/token) | Mean / p95 reduction |
| --- | ---: | ---: | ---: |
| 384 / 320 ([primary](GRANITE_WORKLOAD16.md)) | 717.33 / 731.94 | 541.17 / 579.96 | 24.56% / 20.76% |
| 224 / 288 | 713.55 / 722.06 | 607.53 / 632.66 | **14.86% / 12.38%** |

Narrow ABBA period means in execution order: 713.28 / 606.11 / 608.95 /
713.83 ms/token. Both preregistered ratio thresholds passed. Frequency won
16/16 prompt means; the one-sided 95% paired-prompt bootstrap upper mean
ratio was 0.8584 (point 0.8514). The unit is the prompt, not each of the
96 decode intervals per arm. P95 is pooled over these short continuations,
not service tail latency. Timing includes packet reads, checks, H2D,
compute, synchronized score copy and trace work, not process startup.
All 448 measured forward rows across the clock plus both older warm-ups
in each worker passed the same numerical and traffic replay.

Narrow frequency had a timed host peak of 185.06 MiB and engine peak of
275.98 MiB. Across the separately executed experiments frequency took
66.36 ms/token longer on average at the smaller cap; this descriptive
comparison is not an interleaved causal timing test of the two caps. The
clean within-budget comparison is frequency versus zero. No quality-matched
external speed, whole-GPU VRAM, or long-context serving claim.

WSL archive `progressive-1/native-granite-v1/tight16-v1`, adjacent to
`workload16-v1`; [SHA-256 ledger](evidence/granite-tight16.sha256).
From the source checkout:

```sh
PYTHONPATH=src:scripts python scripts/granite_workload_report.py "$TB" docs/evidence/granite-tight16.sha256 --tight --clock
```

Mac independently replayed the original worker files and reproduced
the WSL final report byte-for-byte (`56e85277…d1c6b`). The guest read
counter had zero excess over the expected expert file bytes on every
measured qualification position, all three policies. Linux: 1,007 Python
tests passed; Mac: 980 passed, 27 explicit skips; native CPU: 13 passed,
20 platform skips. Next: qualify [coalescing at the same byte bill](GRANITE_COALESCED.md).
