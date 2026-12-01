# Prospective internal timing gate: authenticated frames vs the paired incumbent

Freeze before drawing new prompts or timing either arm. The profiler's
eight prompts and the sixteen qualification prompts are **not** the new
test panel. No new data or model. Take 16 stratified 16-ID spans from the
existing pinned Granite-tokenized WikiText **train** stream (seed 620431).
Exclude specials and four-grams shared with the original short histories,
past-8 panels, the earlier 16-token prompts **and their entire 32-position
histories**, or any already accepted new span. Keep the two previous
unscored warm-ups; no route, loss, margin or time influences selection.
Use `scripts/granite_workload_freeze.py TRAIN ASSETS PAST_INPUTS NEW_JSON
--context32 SHORT_ORACLE --cert-clock CONTEXT32_ORACLE`. Never replace a
drawn prompt on failure. This is a systems panel, not a language test.

- Start only after both old waves / both budgets pass the frame-certified
  qualification. On the new panel first check the incumbent paired worker
  and the certified one from empty KV, prompt only: every input, greedy ID,
  complete vocabulary score, ordered route, offset, file/H2D byte and stop
  policy must agree. No timing from this qualification. The two policies
  differ only in validation; both read the same paired expert layout.
- Independent clock: same binary in both modes, no GNPHASE, same 2 warm-ups
  and 8 measured requests per wave, batch 1, 16 prompt + 16 self-fed decode
  positions. Tight then wide, zero swap. Four periods A/B/B/A per budget
  (A ordinary paired, B certified paired), reversing wave and scored prompt
  order in odd periods. Each process can see only the current prompt stream,
  necessary weights and its own output. Only B receives the pinned table.
- Recheck every period against its qualified histories. Use the existing
  `clock_panel(...,decode_steps=16)` rule per budget: mean and p95 B/A
  ≤0.90, at least 12/16 prompt-mean wins, one-sided 95% mean-ratio upper
  bound <1 from 5,000 paired prompt bootstrap draws, seed 620420. Two
  temporal repeats; 16 prompt clusters, not 512 independent prompts.
  Report both budgets separately, failures included. Separate process /
  table admission and first token from synchronized warm forward times;
  no end-to-end external latency claim. Gross admission, table bytes, host
  peak and tracked device usage must not be hidden.

Even a pass establishes a **within-HARP-Q** effect of authentication on this
model and hardware. It neither reverses the old paired-layout result nor
establishes superiority to an external engine or a cross-family Q1 claim.

Panel frozen offline on WSL after four successful original-panel scopes.
Source `403c94a`; `context32-v1/cert-clock-v1/panel.json` SHA-256
`1e7590c772916eefb9e53e1de551ba29d9053e756e9d4f5eef864c32efcffdec`.
Mac verified the content hash and independently found no four-gram
overlap with the excluded histories or any earlier accepted new span,
for all 16 prompts. This is an input identity, not a timing result.
Do not redraw.

### Execution and replay

WSL2 on the Windows host, RTX 4090 GPU 0 only. The frozen supervisor
(`70a57cd`) runs the same enrolled executable for both modes **within
each budget**; only B receives the frame table. Both arms retain the
same post-read integrity requirement. Each process starts from an empty
request cache, reads only its prompt view and never mounts another arm's
outputs. Neither weights nor traces with full logits belong in Git.

`scripts/audit_granite_cert_clock.py` rebuilds each projection read
from that process's ordered top-eight IDs, the frozen placement and the
previous positions *within the same request*. It checks paired read
counts, file offsets, byte counts, post-position GPU and RAM residency,
full-vocabulary score bits and native feedback. It also checks that no
two process scopes overlap, including across admission and measurement.
Group peaks are whole-cgroup memory; device peaks cover tracked native
allocations, not the entire Windows GPU client.

Replay with `PYTHONPATH=src:scripts`. `CTX` is the existing
`native-granite-v1/context32-v1`; its peer archives contain the sealed
frequency placement and frame qualification. Inputs are receipts, not
new prompts. On the GPU host:

```sh
python scripts/run_granite_cert_clock.py "$ROOT" "$WORKER_SRC" "$CTX"
python scripts/audit_granite_cert_clock.py "$CTX" "$QUAL_SHA"
# Save the successful canonical JSON as cert-clock-v1/qualification.json.
# Use the auditor's scripts directory for the following launcher, and pass
# the original worker source directory so the supervisor stays unchanged.
python scripts/run_granite_cert_clock.py "$ROOT" "$WORKER_SRC" "$CTX" --measure-qualified "$QUAL_SHA"
python scripts/audit_granite_cert_clock.py "$CTX" "$QUAL_SHA" --clock-pin "$CLOCK_SHA"
```

For offline replay, copy both ledgers, all actual idle/progress receipts
(`idle-*.json`, `scope.json`, `period.json`), every `native.log` and
`io.txt`, the four request views, panel, canonical result JSONs, and the
actual `scores.bin` and `routes.bin` from tight/qA-0 and tight/qA-1.
Run `python scripts/granite_cert_content.py "$CTX/cert-clock-v1" "$QUAL_SHA"
--clock-pin "$CLOCK_SHA"` before repeating the audit. Reversal is by whole
request; the two warm-ups are kept first. Existing or assembled bytes
must match the corresponding **actual GPU period's digest**. Neither
timings nor I/O events are synthesized. Qualification-only replay omits
the clock files and the `--clock-pin` option.

Clock endpoints use synchronized continuation forwards, positions 16–31.
Secondary observations separate supervisor table authentication, process
launch to table-ready (includes other startup), first warm-up prediction
as seen by the supervisor, gross worker duration, and scored prefill
forward time. The first-prediction observation is polled, not an exact
GPU timestamp or the first-token distribution of the scored prompts.

### Result: fresh prompt-only numerical and physical qualification passed

All eight GPU 0 scopes passed. In each budget, the two validation
modes agreed on 256 self-fed continuation positions across the 16
scored prompts, every one of the 25,165,824 FP32 score values over all
32 forward positions, and 12,288 ordered top-eight routing decisions.
Both budgets also reproduced each other's numerical output. Every
projection event agreed with independent reconstruction; no unselected
expert was read. The two unscored warm-ups per wave also passed replay.

| Host / tracked GPU cap (MiB) | Paired reads | Guest expert file bytes | Expert H2D bytes |
| --- | ---: | ---: | ---: |
| 224 / 288 | 42,580 | 63,544,590,336 | 62,619,549,696 |
| 384 / 320 | 37,507 | 53,626,699,776 | 58,551,828,480 |

Each bill is for 16 × 16 continuation positions in **one mode**, not
the sum of both. Within each budget the bill did not change with the
certificate. This is a guest file-traffic result, not a NAND measurement.
See the [qualification receipts](evidence/granite-cert-clock.sha256).
No speed conclusion from these admissions. The independent clock opened
only after comparing the complete sealed qualification.

### Result: authenticated lookup passed the independent decode clock

All sixteen timed scopes passed physical and numerical replay of both
orders; the eight earlier admissions were excluded from time estimates.
WSL2/ext4, Windows driver 610.88, RTX 4090 GPU 0, CUDA 12.9.86, GCC 12,
SM89. Batch one, four periods per budget, two preceding warm-up requests
per wave; 16 distinct 16-token prompts, each followed by 16 autoregressive
forward intervals. Each arm has 512 intervals but only 16 paired prompt
clusters and **two** temporal repeats. No swap/OOM.

| Host / tracked GPU MiB | Ordinary mean / p50 / p95 ms | Certified mean / p50 / p95 ms | Mean / p95 reduction | Wins | One-sided 95% upper mean ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 224 / 288 | 452.79 / 453.52 / 472.37 | 244.77 / 241.47 / 269.05 | 45.94% / 43.04% | 16/16 | 0.54284 |
| 384 / 320 | 402.66 / 405.12 / 429.06 | 218.39 / 218.45 / 239.81 | 45.76% / 44.11% | 16/16 | 0.54345 |

Period means (ms), ordinary vs certified: tight (454.78, 450.80) vs
(245.16, 244.37); wide (400.50, 404.83) vs (217.21, 219.57). Both
budgets passed all four criteria. The trained file reads, H2D bytes and
per-traversal bills in the preceding table stayed exactly equal between
arms. The approximately 46% decrease is a validation-path effect at
fixed precision and packet layout, **not** fewer expert reads or a
46% improvement vs llama.cpp. The previous layout-only 10% gate remains
failed. No claim about held-out language quality or total GPU-client VRAM.

**Startup is separate.** Ranges over the four processes in each cell,
ordinary → certified; first prediction is for the first unscored warm-up
as observed by polling. Mean scored prefill sums 16 forwards per request.

| Host MiB | Launch → first prediction (s) | Scored prefill (s) | Gross 10-request process time (s) | Cgroup peak (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 224 | 6.925–7.251 → 3.905–3.948 | 7.326–7.387 → 3.986–4.048 | 144.92–146.66 → 78.71–79.37 | 224 → 224 |
| 384 | 6.035–6.108 → 3.523–3.651 | 6.588–6.725 → 3.656–3.759 | 129.11–131.43 → 70.68–72.55 | 301.02–303.10 → 302.87–304.35 |

Tracked device peaks were unchanged: 277.15 and 306.40 MiB respectively.
Certified workers required the 1,572,904-byte host table: supervisor hash
0.701–0.793 ms; process launch → table-ready 10.32–10.75 ms (also includes
launch/inventory). The [offline enrollment](GRANITE_FRAME_CERT.md) read
1,484,783,616 bytes once and is **not** in either per-token figure. The
full ledger, reports and raw timing/range bundle are pinned in
[the evidence list](evidence/granite-cert-clock.sha256).

On the Mac, independent replay of the portable receipts reproduced both
WSL report files byte for byte. The post-clock WSL source regression then
passed all 1,131 tests. Its first attempt had eight native-loader errors
because the test process used the wrong library search directory; the
failed log was retained, the environment corrected, and the complete test
suite rerun. No timing scope was rerun or replaced.
