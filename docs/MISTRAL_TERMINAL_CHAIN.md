# Terminal residual path on full Mistral

## Registered profile (not a latency competition)

Keep the [qualified early down-loan path](MISTRAL_DOWN_LOAN.md), hybrid
precision, fixed inputs, budgets, and all integrity checks. GPU 0 only,
one warm row (4), two measured rows (40,41), one 16-token prefill plus
eight single-token decodes. No new model or validation data. No change
to timing gates or cache placement. The previous external panel found
a +127.90 ms/position disadvantage when HARP read terminals, versus
−77.36 ms without a terminal read; this association is not a causal
decomposition. Do not rerun native Q4 or open cross-family confirmation
for this profile.

Trace unmodified O_DIRECT preadv, native base/middle/terminal checks,
the terminal host bytearray construction, H2D on the actual device
timeline and the consuming expand kernel. Distinguish prefill, ordinary
streaming (steps 1,2,8), filling a newly allocated cache (3), hits
(4–6), and release plus direct demand (7). Prove each terminal pointer
is the cached slice or the actual on-demand upload passed to the kernel.
Match all device chains, even for the odd layers with no terminal.
Validate offsets/dependency order, entire address multiset, actual H2D
totals, full scores, active KV, memory cap and original data sources.
Report time in distinct intervals as a union when overlaps are possible;
the expand kernel consumes all stages, not only the terminal.
Reject quantitative timing attribution if the absolute pooled decode
median perturbation exceeds 10% against uninstrumented E on the same
rows. Do not silently drop ambiguous groups or change the cutoff.

The first profile was rejected: 1 of 144 down loans (row 40, step 6,
layer 23) had an exact 33,030,144 B H2D but its end stamp lay 4,697 ns
after the normal fence's host marker. All 2,688 terminal transfers
followed their checked host copies. Preserve the raw first trial; do
not turn its clocks into a result. A second, separate diagnostic must
read back the first/last 32 B of each *actual* down-projection target
after the original event fence, compare with the still-live source,
and only then release it. Keep the normal marker visible. Require
two 32 B device-to-host activities in order after every corresponding
H2D, preserve all original H2D/demand gates, and retain the same 10%
observer limit. This adds evidence transfers, not a production change
or extra waits to make timestamps fit.

Follow-up screen after the physical qualification, before inspecting its
donor results: can a request-local host terminal cache be funded by existing
common host entries? Select the largest exact byte fit (fewer donors, then
earliest execution order; uniformly spaced eligible terminal groups), using
no per-packet timings in selection. Verify the original RAM plan from the
actual first forward, every added/removed extent, no savings on first fill
or existing GPU hits. Compare measured terminal syscall + proof + materialization
that would disappear against eight times the evicted donors' observed cold
read + SHA cost on each archived prefill (a proxy, not a decode clock).
No H2D credit. Only consider timing this static placement if the optimistic
proxy on **both** histories exceeds 5% of their uninstrumented request sum.
Disclose extra bytes even if timings appear promising.

## Qualified GPU 0 profile

Same Mistral-7B-v0.1 hybrid weights; batch one; 16-token prefill + 8
teacher-forced decodes. Physical RTX 4090, driver 610.88, Threadripper
PRO 9955WX, WSL2 6.6.87.2/ext4, PyTorch 2.7.1+cu126, FP32/TF32 off.
Host high/max 1,472/1,536 MiB, no swap; board/allocator cap 2,560 MiB.
One warm history and two measured histories. Peak observed board 2,552
MiB, charged host 1,529,974,784 B, no high/max events. This is a
diagnostic, **not** another HARP/native performance replication.

The readback run passed all 8,064 group-to-expand chains: 2,688
terminal reads/fetches, 1,344 GPU hits and 4,032 odd-layer groups
without a terminal. Every miss followed its own verified middle, at
its exact expected offset, and the consumer used the device address
that the stream or cache-fill path actually produced. The two readback
copies after each of the 144 measured down loans accounted for 9,216
extra diagnostic D2H bytes. No additional weight reads or H2D:
52,876,541,952 H2D B over the 18 forwards, matching by forward. Exact
scores and active KV matched E; read multiset matched the parent.
In this independent run no down H2D end exceeded the normal fence
marker, even before accounting for the readback. This does not repair
the first trace or identify the ultimate cause of its clock discrepancy.

| Mean ms/forward (measured instances) | Terminal preadv | Terminal CRC/SHA & dependency proof | Host bytearray | Actual terminal H2D | Terminal CPU + H2D union | Cache transition |
|---|---:|---:|---:|---:|---:|---:|
| Prefill (2) | 91.70 | 67.62 | 5.71 | 8.52 | 173.55 | 0 |
| Ordinary decode, 1/2/8 (6) | 109.56 | 67.28 | 5.76 | 14.05 | 196.65 | 0 |
| Fill on first use, 3 (2) | 107.60 | 66.41 | 4.37 | 8.52 | 186.90 | 6.04 |
| GPU hit, 4/5/6 (6) | 0 | 0 | 0 | 0 | 0 | 0 |
| Release + demand, 7 (2) | 105.43 | 67.08 | 6.14 | 8.52 | 187.17 | 1.94 |

These are terminal-path intervals, not the whole model. Hit steps still
verify mandatory parents and execute the GPU kernel. For example,
even-layer parent checks took 228.10 ms on hit steps, and the even-layer
expand kernels took 18.15 ms. Group intervals may overlap other work:
ordinary terminal CPU time with **no measured device activity** was
182.45 ms. Do not add the union column to its components, or interpret
storage time as NAND time / achievable savings.

**Observer sensitivity:** pooled median decode differed by −1.50% from
uninstrumented E on the identical two rows, inside 10%. But step 1 was
**36.9% / 32.9% slower**; the pooled test conceals a position effect.
Do not use that first-step forward or H2D timing as a serving estimate.
For ordinary steps **2 and 8 only**, the corresponding four means were
107.87 / 67.12 / 5.89 / 8.51 ms; step 1 alone was 112.95 / 67.60 /
5.51 / 25.12. The ranking of disk and proof persists without step 1.
Only an uninstrumented matched comparison can establish a speed change.

## Placement ruled out for now; different schedule qualifies for a witness

The static RAM screen found eight common donors funding **all 224
terminal groups** exactly (210 MiB), without using timings to choose
them. Per request, relative to E: **+1,761,607,680 B** donor reads,
**−1,101,004,800 B** terminal reads, net **+660,602,880 B (630 MiB)**,
despite 1,056 fewer direct calls. Prefill still reads the recipients;
GPU hits need no RAM terminal. No guest savings are credited on those
steps. Optimistic service removed was 897.61/912.06 ms per request,
versus donor cold-service proxies of 8 × 124.38/123.72 ms: net
**−97.45/−77.67 ms of estimated savings**. These are not measured
slowdowns. Neither reached its ~605–610 ms screen threshold. Do not
open an A/B for this placement.

The sum of per-group fixed windows from completed middle verification
to **the same group's** terminal demand was only 252.64 / 247.47 ms
after taking minima with actual read+proof. Compare the earlier
447.72 ms external median deficit; different samples and clocks.
Instead screen overlap of terminal A's read+proof with the **immediately
following group's** base/middle proofs, strictly within an even layer.
The pinned kernel writes disjoint 1,024-row ranges in both gate and up
matrices; no cross-layer/token assumption. No credit for odd layers,
hits, the last group of a layer, H2D, speculative reads or new threads'
free throughput. There are 208 eligible edges per miss forward. At
unchanged service times the sum of per-edge minima was **874.15 /
876.44 ms per request**, above 609.64 / 604.25 ms respectively. The
old trace did **not** perform that overlap; simultaneous verifiers
may contend. These are not speedups, and do not meet an external gate.

**Next experiment:** one outstanding verified terminal ticket in the
same layer. Bind forward, layer, row, generation, parent digests and
exact file extent. Do not submit until the existing parent and middle
have passed. While A reads/checks its terminal, prepare B's independent
parents. Keep expand order A then B, join and check before consumption,
and drain before final group, layer/forward/cache transition or error.
Keep one terminal scratch; holding B's parents costs **3.5625 MiB raw
device payload**, before allocator rounding. Measure actual peak rather
than assuming it fits. No runtime default, cache swap, weaker proof or
extra guest bytes. Require full scores/KV, exact addresses, transfer
ownership and corrupt/stale-ticket tests before timing against E and
a matched serial ticket. Reopen native only if both timing gates pass.

## Replay

Use the [sealed E environment](MISTRAL_DOWN_LOAN.md#reproduction-on-the-qualified-wsl-host).
Set `TP` to a fresh private directory, prepend it to `PYTHONPATH`,
retain `DL` and its parent variables, and stage the supplied observer,
launcher, audit and pure Python modules from this repository. From TP
run `bash launch_terminal_chain.sh readback`. Only in the new directory:

```sh
(set -C; "$py" audit_terminal_chain.py > profile.json)
(set -C; "$py" screen_terminal_exchange.py > exchange.json)
(set -C; "$py" screen_rolling_terminal.py > rolling.json)
```

The two latter scripts run on sealed records, without new inference.
Compare their stdout byte-for-byte on replay; never overwrite the
prior observations. Private directory below DL: `terminal.VOjE91`
(rejected), child `proof.3QOxYK` (accepted). [Source and evidence
identities](evidence/mistral-terminal-chain.sha256); no weights or
raw benchmark files in Git.

The accepted audit, both opportunity screens and the rejected-trace
diagnostic replayed byte-for-byte. Four targeted deterministic tests
passed in the WSL interpreter. Mac `make check demo` (project CMake,
explicit CUDA OFF) ran 1,898 Python tests including 38 explicit skips;
15 CTest entries executed and 20 platform cases skipped. The final
GPU 0 sample was 0 MiB / 0%. No Mac timings enter the evidence.
