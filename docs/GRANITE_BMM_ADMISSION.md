# Granite: numerical parity and memory admission are different tests

This is a repair to the [32-position systems experiment](GRANITE_CONTEXT32.md),
not a new quantization recipe or a result against an external engine. Original
failed waves, ranks, prompts, checksums and both physical budgets are unchanged.

**Reference identity.** GPU 0 (RTX 4090), WSL2, PyTorch 2.7.1+cu126,
cuBLAS runtime version 120604. The wheel's two math libraries have different
SHA-256 hashes from the toolkit's copies. The reference called
`cublasGemmStridedBatchedEx`, 16 BF16 products in a batch, FP32 compute,
default math, default tensor-op algorithm; PyTorch supplied a 32 MiB workspace.
For QK, the left column-major operand is transposed, shape (keys,1,64); for AV
it is not, shape (64,1,keys). Capturing the actual GPU kernel names showed that
24-key AV dispatched a CUTLASS **16×16×16 WMMA** kernel. This explains why
trying more scalar summation orders was not the right next experiment.

**Independent bit witness.** Seed 620426, all key counts 1–32, eight panels
each, with signed cancellation terms, repeated KV heads and nonunit inputs.
Also all six same-coordinate cancellation permutations at 13, 23, 24, 25
keys. The resulting 280 cases contain 560 products, 362,464 BF16 outputs.
The reference process saw no model and the native worker saw only operands;
comparison was external, bitwise (including signed zero) with exact framing.
Zero-output controls differ from the oracle. No tolerance, replacement prompt
or fitted output correction.

| Standalone path | Exact output | Host RAM observation |
| --- | --- | --- |
| Pinned cuBLAS, explicit 1 MiB workspace | 362,464/362,464 in two diagnostic runs | With 224 and 384 MiB host caps it was OOM-killed **twice per cap** before writing a result. At 1,536 MiB, peaks were 464,613,376 and 462,942,208 B. Not admitted. |
| Compact CUDA, no cuBLAS dependency | Same complete bits in all four runs | Two runs per original cap; peaks 103,710,720–104,435,712 B, no OOM, zero swap. |

The compact path uses the scalar schedules frozen in the earlier independent
study for 63 shape/operation pairs. For 24-key AV alone it uses two BF16
WMMA steps with zero padding, FP32 accumulation and a single BF16 cast. It
does **not** store reference outputs or consult model IDs. The full model reads
the existing grouped KV directly, keeps the softmax on GPU and reuses the
future attention projection's buffer; no extra global allocations.

**Memory accounting caveat.** The isolated native witness really allocates
and touches the maximum long-model engine+cache payload (290,611,312 or
321,282,160 B according to budget) plus 1,118,208 B of test buffers. Host
memory is **not** a simulation of full-model residency. Synchronized
`cudaMemGetInfo` samples after the ballast showed a further 2 MiB device-wide
low-water delta for the compact path and control, 10 MiB for diagnostic
cuBLAS. This is a device-wide sampled difference, **not** a per-process peak
or a proof that a library cannot make untracked temporary allocations. The
unchanged guard and real host group must pass again in the actual decoder.

**Replay.** Archive: `context32-v1/bmm-v1`. Generate the operands and golden
bits with `scripts/granite_vendor_oracle.py FOLDER`. In a fresh evidence
directory build `harpq_granite_{vendor,compact}_witness` (explicit CUDA ON,
SM89, G++12, `HARPQ_GRANITE_CONTEXT32=ON`, tight flag for the tight build).
`scripts/run_granite_vendor_witness.sh ROOT DIR BUDGET MODE REPEAT EXE_SHA`
binds only the sealed operands, binary and required libraries. Compare with
`granite_vendor_oracle.py FOLDER --compare OUTPUT`. Preserve OOM unit logs;
rerun `scripts/audit_granite_bmm.py DIR` outside all worker groups. The Mac
replay of the WSL evidence was byte-identical. [Key pins](evidence/granite-bmm.sha256).
The full decoder is opt-in with `HARPQ_GRANITE_ATTENTION32=ON`; run the
original qualification command using `compact32` instead of `wave32`.
This writes a separate `context32-v1/compact-v1` archive, never replacing
the original failure.

**Original failing real-model wave, replayed.** Same sealed token IDs, both
warm-ups and eight measured 32-position histories, separate stage files.
The compact decoder matched 256/256 complete measured score rows instead
of 158/256; all 6,144 ordered layer selections instead of 5,934. Every
actual expert projection, source, read range, byte bill and H2D request
passed. Measured expert-file bytes 63,860,146,176; H2D 62,668,111,872;
both totals equal their original-wave totals despite the original route
errors. Peak host 234,881,024 B, peak tracked device 290,611,312 B, **identical
to the old wave**, zero OOM or swap. Mac replay reproduced WSL's full wave
report byte-for-byte. This is an accuracy and residency gate, not a clock.

**Second stage wave.** The other eight registered histories also matched
256/256 complete rows and 6,144/6,144 ordered layer decisions, at the same
peaks. Thus under the tight budget with separate stage files the *complete*
16-prompt panel matched 512/512 rows, 25,165,824 vocabulary scores,
12,288/12,288 ordered layer decisions, and 196,608 selected projection
requests. Guest expert-file bytes were 128,289,472,512; H2D bytes
125,516,414,976, exactly the totals forecast from the independent oracle.
Prompts and generated IDs were teacher-replayed in these native admissions;
these are neither free-running production timings nor an external quality win.

**Both physical layouts, tight budget.** All four independent workers passed
the same checks under 224/288 MiB, including the two unscored warm-ups per
wave. The Mac aggregate audit exactly matches the WSL report. Over the 16×16
decode forwards (prompt processing excluded), separate files needed 259,674
expert read calls; coalesced extents needed 85,134. Both read 63,414,829,056
expert bytes and transferred 62,556,930,048 bytes H2D. Over all prompt and
decode positions, 24,492/196,608 projection requests read no expert file;
13,404 read only a missing suffix. Actual expert file bytes are guest-side
ext4/O_DIRECT counters, **not** a Windows-host physical NVMe counter.
Single RTX 4090 GPU 0, driver 610.88, unmodified weights/ranks, batch one.
Do not use these qualification workers' latencies to claim a speedup.

**Joint admission, both budgets.** Eight distinct nonoverlapping worker
scopes passed. Each layout/budget matched all 512 complete measured score
rows and 12,288 ordered layer choices on the **same 16 requests**. Counts
below are for positions 16–31 only (256 forwards per layout/budget):

| Host / tracked GPU cap | Expert reads: separate → coalesced | Expert-file bytes, either | H2D bytes, either | Peak tracked GPU, either |
| --- | ---: | ---: | ---: | ---: |
| 224 / 288 MiB | 259,674 → 85,134 (−67.2%) | 63,414,829,056 | 62,556,930,048 | 290,611,312 B |
| 384 / 320 MiB | 218,772 → 74,810 (−65.8%) | 53,362,753,536 | 58,532,659,200 | 321,282,160 B |

The larger placement also reduces guest file bytes by 14.7% over **whole**
requests (128,289,472,512 → 109,423,951,872 B). Across all eight scopes
there was no swap, OOM or oracle mismatch. WSL and Mac independently replayed
the raw workers to the same `qualification.json` digest. Mac CPU checks and
Linux's 1,021 Python tests passed (27 explicit platform skips on Mac, none
in the Linux Python suite). The seven-position release clock still replays to
its original digest after extending the reporter. Results below this point
require new, independent timed periods, not the qualification traces.

To replay: from the compact archive use `granite_layout_report.py ARCHIVE
qualification.sha256 qualification-pair --context32 ORACLE_SHA` (pins in
the evidence ledger and original context study). `run_granite_layout.sh
ROOT SRC NATIVE_STUDY tight|wide compact-clock EXE_SHA` rechecks both
qualifications, runs ABBA, and verifies all workers' arithmetic and I/O
again. Wide also verifies the finished tight clock before starting. For a
finished study, use the union of the binary and 24 receipt pins as the
ledger and pass `pair --context32 ORACLE_SHA`.

**Subsequent independent measurement:** the [completed 32-position
clock](GRANITE_CONTEXT32.md#independent-clock-on-the-corrected-reader)
passed its mean and p95 thresholds at both caps. Those timings come from
the separate ABBA periods, not from the admission workers above.
