# Does smaller-ahead beat larger-serial when either cap goes first?

Prospective same-GPU test of the [prior, order-confounded crossover](GRANITE_READ_AHEAD.md).
T = 224/288 MiB host/tracked GPU with one selected expert read ahead;
W = 384/320 MiB, serial. Compare deployment configurations, not just RAM
or just the host thread. No new models, native code, settings, prompts,
or candidate selection. Before launch replay both previously sealed passes.

Eight fresh single-request processes in four **adjacent matched pairs**:
`wave0 WT | wave1 TW | wave1 WT | wave0 TW`. Thus each set of eight scored
prompts sees each order once. Each process: original two warm-up requests
then eight 16-ID prompts, native self-fed 16-step continuation. Unchanged
expert cache reset, file certificates, GPU 0 lock, idle checks, original
caps and zero swap. Same wave is not an independent new quality panel.

Verify fresh score bits, ordered routes, generated history, authenticated
file ranges, staging counts, actual H2D, caps and real peaks in every scope
against its own admitted arm. Require strict scope order, one boot, distinct
scopes, no overlapping intervals. **Gate:** in each of four adjacent pairs
T/W mean and p95 continuation ratios must both be ≤0.95; in each wave
all eight prompt means pooled over its two periods must improve; all
T peaks must be lower than all W peaks at both host and tracked device.
Report all four pairs, absolute times, bytes and peak ranges including
negative results. No replacement of failed periods or new threshold.
This cannot establish total WDDM VRAM, a quality gain, other hardware,
external speed superiority or performance for longer requests.

## Result: confirmed on both orders of each wave

GPU 0, RTX 4090 on WSL2/ext4, driver 610.88, CUDA 12.9/SM89, G++12;
full 24-layer Granite-3.1-1B-A400M-Base. No new model or data. Each row
compares 128 ongoing token steps per arm; two temporal repeats **of the
same eight prompts** per wave. All eight scopes shared a boot, with
idle admission, zero swap/OOM, and distinct chronological intervals.
These are **T vs W** deployment configurations, not a claim that lowering
RAM alone makes an engine faster.

| Wave / actual order | T / W mean ms | Mean reduction | T / W p95 ms | p95 reduction |
|---|---:|---:|---:|---:|
| 0 / W then T | 186.57 / 217.24 | 14.12% | 195.61 / 249.66 | 21.65% |
| 1 / T then W | 189.07 / 221.91 | 14.80% | 197.64 / 246.21 | 19.73% |
| 1 / W then T | 188.83 / 220.13 | 14.22% | 198.57 / 243.42 | 18.43% |
| 0 / T then W | 187.66 / 224.84 | 16.54% | 204.11 / 254.47 | 19.79% |

All four adjacent pair gates passed. All 8/8 prompt means improved in
each wave. Host peaks T: 234,881,024 B (at cap); W: 318,033,920–319,475,712 B.
Tracked device peaks T / W: 290,611,312 / 321,282,160 B. T read **more**
expert data: 31,544,475,648 vs 26,362,871,808 guest file bytes (wave 0)
and 31,870,353,408 vs 26,999,881,728 (wave 1). Expert H2D bytes:
31,208,177,664 vs 29,164,732,416 and 31,348,752,384 vs 29,367,926,784.
The configurations had identical scores, generated histories and ordered
routes, not identical cross-cap traffic. All worker files matched their
own prior arm byte-for-byte for scores, routes and I/O. Full per-step
ranges, eligible issue/consume counts and residency were replayed. No
first-token, end-to-end service, power or physical NAND claim.

Reproduce within the retained WSL `context32-v1/balanced-caps-v1`:
`PYTHONPATH=src:scripts python scripts/audit_granite_balanced_caps.py CTX STUDY CLOCK_LEDGER_SHA`.
The [evidence ledger](evidence/granite-balanced-caps.sha256) pins code,
checksums and a portable archive without duplicate scores. Independent
Mac replay reproduced the final JSON byte-for-byte. Registered `b0013f5`,
worker `34177cf`, auditor `f1cf74d`. This resolves the old cap-order
confound on these prompts and host; not a new language-quality panel.
