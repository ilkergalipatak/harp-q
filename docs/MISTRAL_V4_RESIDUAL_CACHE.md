# Can V4 reuse optional packets without hiding the cost of displaced parents?

Preregistered WSL2, one RTX 4090 (GPU 0), no downloads. Keep Mistral V4
`down60-twopass` (20 up, 60 down, 12 down refinements); change residency,
never requested quality. Record the actual ordered paid groups for every
layer and position on existing train-development panels A and C. Require
the original compact score hashes on both and extended-trace agreement
with the original single-position witnesses. These are causal decisions
on teacher-forced histories, not latency measurements or new independent
texts. No panel E or evaluation split. Fit fixed hot leaves on A only;
report C in full (64 independent 64-position windows; positions 16–63
scored for steady state). Empty data cache at each new window, admit on
first demand only. Tokens never borrow another window's cache contents.

Reserve either zero, two, or eight of the first 11/32 whole, formerly
RAM-resident W4 gates at the 2/4 GiB envelopes. A gate donates exactly
32,116,224 compact bytes, not its padded disk size. Account for metadata
and complete 143,360-byte frames; charge both original G0 and diagonal T1
files on **every warm position** for every displaced gate. This tests
trading already-occupied RAM, not growing host allocations. Compare
fixed calibration frequencies against a causal last-token predictor;
report optional hit bytes, displaced parent bytes, net guest bytes and
an optimistic future-aware upper hit bound. A cached deeper child cannot
execute without its verified predecessors. No changes to KV or VRAM.

Replay actual miss offsets and displaced gate files in WSL with eight
O_DIRECT readers; both sets of files are authenticated outside the clock.
On C row 0 use positions 16–21 chronologically with all prior cache state;
repeat schedules in reverse treatment order, comparing the same positions.
No-cohort batching, cache promises, or token-latency claims from these
storage-only times. Require lower mean and p95 in both orders and report
whether wide-case service alone fits 51.635 ms. If the fixed-pool trade
cannot work, distinguish it from using measured free cgroup space without
evicting parents: the latter requires a fresh full-process peak witness.

Physical control: GPU parent slots hold all W6 attention. At 4 GiB RAM
holds all gate/up/down parents before donation. At 2 GiB RAM holds the
first eleven gate matrices and layer 0 up; all other V4 up/down parents
and the remaining gates are read. This exactly exhausts the earlier
occupied pools at either cap. Simulate no optional prefetch. Fixed
placement ranks A's leaf counts (key order breaks ties); last-token
placement splits slots among layers/roles proportionally to 20:60:12,
then keeps the highest ranks actually used by the preceding token.
Index keys include layer, band and role/stage under one immutable bank.
Gate donations start at layer 0. The same 64 KiB control allowance is
deducted from every nonzero donation. Test all five schedules in both
orders, at each cap, eight readers, position 15 excluded as warmup. The
reader obtains all miss addresses up front and times direct I/O only;
no simulated hit is counted as a physical read or compute result.

## Conditional full-process experiment, before building the live V4 operator

The frozen eight-gate-sized static dictionary saved >200 MB of optional
bytes on C but replacing eight gates cost 264.24 MB. Test an alternative
funding source, not a retroactive reprice: retain *all* original parent
slots, allocate the same static frame dictionary out of unused process
headroom, in fresh actual 2/4 GiB zero-swap scopes. Empty at start, data
arrives only on first use. Both paths use CPU-resident W4 gates when
already present. No upcoming group IDs, hidden states or future labels
in the model graph. Serve C row 0 positions 0–21 sequentially on GPU 0
with live KV and the actual V4 (20;60,12,0) gate-dependent routing.
This short teacher-forced run permits paired comparison to each frozen
causal decision; it is not free generation or new PPL evidence.

Run 4 GiB cache then plain, 2 GiB plain then cache. Compare every logit
between arms, argmax and realized purchased sets to the GPU language
oracle, and every charged miss vs the separate past-only simulation.
Report all six post-prefill times, processes' actual peaks, H2D (cache
in RAM should not reduce H2D), and misses in bytes. Fail closed on
disagreement and do not describe six positions as publication evidence.
Success requires no OOM, ≤1,728 MiB reserved GPU allocator, identical
per-budget live logits, same paid sets and ≥10% mean/p95 improvement
in both caps; preserve the external quality and clock requirements.
After isolating the frame-store implementation for malformed-prefix unit
tests, repeat the four cells in reverse order on the final sources. Also
export the 22 complete dense oracle logits on C for an independent
per-position relative-L2 gate of 0.005. Count repetitions as checks on
the same evidence, not additional independent text.

## Matched conventional control (registered before timing Q4)

Use the existing pinned llama.cpp b6000 Q4_K_M private GGUF, 14 of 33
layers offloaded, eight CPU threads, on the identical 22 teacher-forced C
inputs. Use 22 width-one calls and the same six steady-state positions,
not a batched prefill or a run-until-EOS clock. In fresh no-swap scopes
run 2, 4, 4, 2 GiB; verify the entire private GGUF is evictable before
each cell. Time decode, synchronization, and argmax; exclude emitting
logits to the verifier. Check all returned argmaxes independently and
the complete score digest across repetitions. Compare to both live
waves; this matches text and host caps, **not** GPU placement/peak or
argmax implementation. No new text, weights or network access.

## Results — 2 December 2026

**Keep the on-demand RAM cache when there is verified spare host memory.
Do not evict mandatory gate parents to fund it. Do not promote this V4
implementation over Q4_K_M.** These conclusions are about three different
comparisons:

1. **Trade occupied RAM.** On all 3,072 scored C positions the fixed policy
   with two donors saves 62.86 MB of optional reads but adds 66.06 MB of
   gate reads per token. With eight donors it saves 212.55 MB but adds
   264.24 MB: net **+51.70 MB/token** (decimal MB). The last-token policy
   is worse: +9.93 and +65.04 MB respectively. Even the optimistic upper
   bound on possible hits leaves +1.98 / +7.48 MB. Twenty independent
   direct-I/O runs confirm every charged extent. Eight fixed donors bring
   4 GiB storage-only mean from 86.49/84.95 to 82.04/82.03 ms in the
   two orders, still above the historical 51.635 ms entire-token target.
   Fewer bytes and faster device service are not interchangeable.
2. **Spend spare RAM.** Keep the original parent placement. Load the
   A-selected 1,791 optional frames only on first demand into 256,757,760
   bytes of RAM plus 32,256 bytes of index. In the live 32-layer Mistral
   graph the six scored positions avoid **205,243,733 guest read bytes/token
   on average**, at both caps. At 2 GiB mean guest reads are 2,174.56 →
   1,969.31 MB; at 4 GiB, 422.06 → 216.82 MB. Each steady-state process
   read counter equals its authenticated misses + parent bill + one 8,192 B
   embedding row. These are guest bytes, not physical NAND telemetry.
   The accounted H2D bytes stay at 2,142.07 / 1,468.83 MB per token:
   unlike a VRAM cache, a host hit still needs an upload.
3. **Compare a conventional alternative.** Q4_K_M clocks below use the
   same IDs, serial history, eight threads, GPU 0 and host cap; they do
   not enforce equal GPU residency. Q4 offloads 14/33 layers; its log
   reports 1,762.19 MiB CUDA weights and 2,403.18 MiB CPU-mapped weights.
   HARP reserves 1,580 MiB in the PyTorch allocator. Neither number
   is a matched whole-board peak. Q4 hits its host cap in every run
   without OOM; page cache is charged to the cgroup. GGUF load/initial
   faults are not a TTFT claim. HARP includes embedding I/O through
   GPU argmax; llama.cpp includes decode, sync, logits access and host
   argmax. Both exclude writing out logits for verification.

| No-swap host limit, wave | V4 plain mean / p95 (ms) | V4 RAM cache mean / p95 (ms) | Q4_K_M mean / p95 (ms) | Cached V4 / Q4 mean |
|---|---:|---:|---:|---:|
| 2 GiB, first | 3,660 / 3,673 | 3,093 / 3,192 | 924 / 943 | 3.35× |
| 2 GiB, reverse | 3,686 / 3,718 | 3,048 / 3,097 | 932 / 953 | 3.27× |
| 4 GiB, first | 2,181 / 2,205 | 1,552 / 1,588 | 57.44 / 57.97 | 27.03× |
| 4 GiB, reverse | 2,190 / 2,226 | 1,541 / 1,596 | 57.48 / 58.22 | 26.81× |

The internal ≥10% mean **and** p95 gate passes in both orders at both
budgets. Highest cached cgroup peaks were 1,954,394,112 B at 2 GiB and
4,061,835,264 B at 4 GiB; no OOM and no active KV on SSD. Within each
budget, every one of the 22 full-vocabulary live outputs is bit-identical
with and without cache and across repeats. All 22 top-1 IDs and **all
purchased sets and depths** match the independently evaluated dense
quantized oracle, not a BF16 gold model. One within-set ranking differs
per run; maximum logit relative L2 is 1.05e-5 or less. All four Q4 score
files are bit-identical to each other. This does **not** mean V4 and Q4
produce the same logits. The larger prior [panel C quality
comparison](MISTRAL_SPLIT_PURCHASE.md) still stands: PPL 13.0696 for V4,
12.3863 for Q4 (~5.5% higher for V4).

**Scope.** Mistral-7B-v0.1; WSL2 Linux 6.6.87.2, ext4 VHD, Ryzen
Threadripper PRO 9955WX, RTX 4090 GPU 0, driver 610.88, Gen4 ×16 maximum.
CUDA 12.9.86 / GCC 12.4 / SM89 native kernel, PyTorch 2.7.1+cu126,
llama.cpp b6000 shared libraries. Batch one, one existing development
window, 16 serial prefix positions and six post-prefix positions per
wave. The p95 describes these six observations, not a population tail.
No new text or weights, no tuning on panel E, no deployment speed claim.

## Evidence and next decision

The [82-file SHA-256 ledger](evidence/mistral-v4-residual-cache.sha256)
covers GPU receipts, raw 32k-logit outputs, both trace panels, direct
I/O schedules, scoped Q4 logs, tool binaries, host profile and WSL test
log. The private evidence tarball is
`ae8eb24c6e8e47fb7e6d05729e8618583cd1e2b1317c4b4062e92e413fd6b107`;
no weights or raw arrays are checked into Git. Portable replay from the
repository, with `d` the extracted evidence and `prev` the previously
archived split-purchase evidence:

```sh
(cd "$d" && sha256sum -c reuse-ledger.sha256)
export PYTHONPATH=src:scripts
python scripts/audit_v4_reuse.py "$d" "$prev"
python scripts/audit_v4_reuse_physical.py "$d" "$prev" --live --repeat
python scripts/audit_v4_reuse_q4.py "$d"
```

All 82 file digests and all three re-derived JSON reports matched
byte-for-byte on the Mac. Python suite: 1,694 tests on each host
(36 explicit skips on Mac, 26 on WSL); CPU-only Mac native CTest had
no failures. No Mac clock is used in the table.

For fresh measurements use the existing WSL banks and a fresh output
directory: `run_conditional_up_wsl.sh` phases `reuse-screen`,
`reuse-confirm`, `reuse-gold`; `audit_v4_reuse.py --schedule`,
`freeze_v4_reuse_inputs.py`; `run_w2_first_wsl.sh kernel-v4-role`;
`run_v4_reuse_wsl.sh` (I/O only), `run_live_v4_reuse_wsl.sh` (both
orders), and `run_v4_reuse_q4_wsl.sh` (conventional control). Existing
receipts are exclusive-create; never overwrite a historical run.

Next: attribute the 4 GiB hot path to guest I/O, CPU frame verification
and staging, H2D, and CUDA execution on the same positions before changing
the scheduler. Test persistent file descriptors, batched reads or copy
overlap only against an identified cost; preserve prefix verification and
the plain-path oracle. No fresh model family or publication claim until
both external quality **and** latency gates pass on wider independent text.
