# Where does two-tier Mistral spend a decode token?

Registered before the model run. Same four development requests, route,
precision, 16+8 teacher-forced tokens, cache reset, 1,472/1,536 MiB
host high/max and no swap as [the two-tier study](MISTRAL_RECLAIM.md).
Use WSL GPU 0 only, identical allocator and 100 ms board threshold.
No new downloads, quality reserve, kernel shortcut or relaxed checks.

Time the real preadv syscall, common SHA construction, entire gate/up
verification and its nested CRC and SHA constructors. Capture real device
copy, memset and concurrent kernel activities with the installed CUDA
12.6 CUPTI; a monotonic timestamp callback puts them on the same clock
as the CPU. Do not infer kernel time from the span between launch events.
See [NVIDIA's activity API](https://docs.nvidia.com/cupti/api/group__CUPTI__ACTIVITY__API.html).
Keep raw traces private. Only measured forwards are attributed. Each
process runs a full unprofiled warm request before enabling CUPTI.

Require matching score/KV and exact per-step host read bytes and calls
against the sealed two-tier reference. Validate the source, kernel limits,
timed windows and no dropped device events. Charge both compute and copies;
identify the two expansion kernels separately. Report the union of all
observed CPU and GPU spans, their intersection, and the unassigned wall
time. Nested SHA/CRC must not be billed again. Report any instrumentation
slowdown and budget overrun explicitly. A diagnostic is **not** a new
serving latency point; if median decode differs by >10% treat the measured
fractions as diagnostic only, not a decomposition of the old clock.

## Follow-up registered after the profile, before the clock

The profile found gate/up verification at 961 ms per average decode.
Keep the packet bytes, order, direct reads, residency, copy ownership
and proof format unchanged. Compare Python verification, a fused serial
C++ check, and the same C++ check with two verifier threads. Each group
has eight independent packet proofs within a stage; it is admitted only
when all eight CRC32C, SHA-256 and ordered dependency checks succeed.
Use the sealed CRC library and OpenSSL SHA-256, not a weaker digest.
Test independent corruption of CRC, SHA, parent link and extent at
both worker counts before using the GPU. No change to default serving.

Use new scopes with identical limits and no CUPTI. Order by
(workers,block): (0,0),(1,0),(2,0),(2,1),(1,1),(0,1); each block
warms row 4 then measures two original histories. Require exact prior
scores and KV, no extra disk bytes, unchanged cache and H2D bills.
Promote a comparison only for >5% shorter median request, at least 3/4
paired wins, non-worse decode p95 and all budget gates. Compare two vs
one to isolate parallelism, not just two vs Python. No native Q4 rerun;
the previous Q4 timing remains a reference, not a same-session control.

## Profile result

Windows/WSL2 6.6.87.2, ext4, physical RTX 4090 GPU 0, driver 610.88,
Torch 2.7.1+cu126, TF32 off; full hybrid Mistral-7B-v0.1, batch one.
Both profiled processes passed the registered bounds: 2,552 MiB peak
sampled GPU board, 2,153,775,104 B peak allocator reservation, at most
1,535,193,088 B lifetime host memory. Original full scores were identical
byte-for-byte; all measured per-step KV, read, H2D and cache checks passed.
On 32 decode positions the instrumented median was **2,178.71 ms**, +2.53%
vs the uninstrumented two-tier run. Four requests are not independent
evidence for other hardware, models, or input lengths.

| Timed interval, mean per decode | ms | Share of observed wall |
|---|---:|---:|
| Direct read syscall | 489.75 | 21.67% |
| Gate/up packet check, including CRC, SHA, and staging copies | **961.27** | **42.53%** |
| Common projection SHA construction | 231.66 | 10.25% |
| GPU host-to-device copy | 217.26 | 9.61% |
| GPU expansion kernels | 193.39 | 8.56% |
| Other GPU compute kernels | 149.13 | 6.60% |

Inside the 961.27 ms, SHA construction accounted for 703.85 ms and
CRC32C for 138.03 ms; **do not add them to the enclosing check**.
Actual CPU union 1,682.68 ms, GPU union 559.78 ms, intersection
168.64 ms, unassigned 186.26 ms: **2,260.08 ms average wall**
(rounding). Here “CPU union” means the host thread was inside the timed
calls, including waiting on I/O; it is not a CPU utilization percentage.
Unassigned time is not attributed to disk or CPU compute.
Every measured forward ran exactly 613 expansion kernels. CUPTI H2D
bytes exactly matched the common+gate ledger **on all 36 forwards**,
including prefill: the small auxiliary-transfer allowance was never needed.
Only 7.46% of the wall had both observed
CPU and GPU work. The largest measured interval was packet verification,
not storage or GPU math. This extends an [older chunk-authentication
experiment](AUTH_WORKER.md) to this distinct WSL full-model lane format;
parallel verification itself is not a novelty claim.

## Uninstrumented result: parallelism was the useful change

Same four requests, warmup and nine-forward clock. Each path used the
same 381.94 MiB host cache, 1,023.75 MiB common GPU cache, and paid
23,234,347,008 guest read bytes per measured request. Hardware as above;
AMD Threadripper PRO 9955WX, GCC 15.2.0, glibc 2.43, OpenSSL 3.5.5,
OpenMP passive waiting with dynamic teams disabled on all three arms.
Two threads means extra CPU concurrency; it is not free CPU capacity.

| Verifier | Median nine-forward sum (s) | Decode median (ms) | Decode p95 (ms) | Lifetime host peak (B) |
|---|---:|---:|---:|---:|
| Original Python orchestration + native crypto | 21.265 | 2,126.64 | 2,556.95 | 1,494,446,080 |
| C++, one verifier thread | 20.606 | 2,044.28 | 2,704.95 | 1,494,740,992 |
| C++, two verifier threads | **16.492** | **1,674.80** | **2,117.51** | 1,495,134,208 |

Serial C++ **failed** the internal performance gate: request −3.10%,
p95 **+5.79%** vs Python. Two threads passed vs Python (request
**−22.45%**, p95 **−17.19%**, 4/4) and vs serial C++ (**−19.97%**,
**−21.72%**, 4/4). All six scopes had zero high/max or OOM events;
the peak sampled board was 2,538 MiB for all three. Each arm independently
matched all 54 score/KV pairs (162 across arms); private score arrays
matched the original checksum. Not a quality improvement, new quantizer
or reduction in physical SSD traffic.

The final C++ source rebuilt to the **same binary** as the timed trial.
One- and two-thread tests using the real CRC and OpenSSL providers
rejected independent damage to payload, CRC, SHA, parent link and extent,
including corruption in the helper's half. Crypto library identities:
CRC bridge `5d918c6f7dbe6fb10d82e1fd1de70ff8cf00abf8c6697e18f64757239513e51c`,
system libcrypto `5385f0436ac2e284ba8c5fb1488874057c29c04be72dea32add832694f381e28`.

**Decision:** retain the two-thread verifier as an opt-in pilot; do not
promote serial C++ as a performance win. Prior qualifying native Q4
decode medians were **1,058–1,059 ms**, still below HARP's 1,675 ms.
The pass is an internal acceleration, not external superiority or a fresh
quality gate. Next, replicate the candidate on timing-new development
histories against a contemporary native control, holding both budgets and
the integrity policy fixed. If the gap persists, profile the optimized
path before adding I/O lookahead. Do not open the language-quality reserve
or generalize to Marian/Granite on these timings.

Both reports replayed byte-identically. Private leaf:
`reclaim.B2OcGD/spans.TI4dLJ/` and its child `groups.THS3uN/`.
[Profiler and raw-evidence identities](evidence/mistral-stream-profile.sha256);
[three-way clock identities](evidence/mistral-lane-auth.sha256).

## Reproduce

Start in the private `RC` of [the two-tier study](MISTRAL_RECLAIM.md)
with its pinned environment. Use a fresh `SP` under `RC`, export
`SP RC py`, and stage the profile sources there. Use the updated
`run_thin_mistral.py` in `SP`; the original two-tier worker and
sources stay unmodified in `RC/host`. From `SP`:

```sh
inc=$("$py" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')/nvidia
gcc -std=gnu11 -O2 -Wall -Wextra -Werror -fPIC -shared stream_cupti.c \
  -I"$inc/cuda_cupti/include" -I"$inc/cuda_runtime/include" \
  -I"$inc/../triton/backends/nvidia/include" -L"$inc/cuda_cupti/lib" \
  -Wl,-rpath,"$inc/cuda_cupti/lib" -l:libcupti.so.12 -pthread -o trace.so
bash launch_stream_spans.sh
PYTHONPATH="$SP:$RC/host:$RC:$PYTHONPATH" "$py" audit_stream_spans.py "$SP" "$RC"
```

For the follow-up set `GQ` to its fresh private directory, stage the
verifier and clock sources there, and put `GQ:$RC/host:$RC` first on
the original sealed import path. Compile with `g++ -std=c++17 -O3
-fPIC -shared -fopenmp -Wall -Wextra -Werror lane_group_auth.cpp -o
lane.so`. Run `LANE_TEST_LIB="$GQ/lane.so" "$py" test_lane_group_auth.py`,
then `bash launch_lane_auth_clock.sh`, then `"$py" audit_lane_auth_clock.py
"$GQ" "$RC"`. Both launchers create exclusive cells; never overwrite a
failed trial. The launcher pins the original registered parent; when
independently replicating, record a new run identity and retain its parent
separately, rather than pretending its timing hash will be the same.
