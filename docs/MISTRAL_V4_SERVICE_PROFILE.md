# Where does the optimized 4 GiB Mistral token wait?

Freeze before clocks: on WSL GPU 0 only, replay existing C histories 16 and 48,
64 serial positions each; time 16–63. Same verified frame bank, zero-swap
4 GiB scope, GPU allocator, cold fill, demand cache, overlapped mandatory
DMA and native four-worker digest verification. Run row 16 plain then probe;
row 48 probe then plain, each in a fresh process. No newer data or model.
No latency improvement is claimed from instrumentation. Questions:

- Where is foreground time spent after the warm-up (gate, rank, parent
  preparation/fence, io_uring, native verification, staging/child copy)?
- Are transfers or kernels active while the caller is doing other work?
  Report same-stream event brackets separately; an event pair spanning
  synchronous host calls can include stream idle gaps. It is not a PCIe
  hardware timer and device durations must not be added to wall time.
- Do both rows identify the same material foreground cost without changing
  the prediction, paid traffic, or memory limits?

Require each process's full scores, complete routes, native verification
counts, warm guest bytes and completed range identities to equal its pinned
historical reference. Require an exhaustive exclusive wall partition and
the expected operation counts at every measured token. Use a category as a
next optimization target only if it ranks first on both rows, is at least
20% of each mean, and profile vs fresh plain mean differences stay within
10% on both. Otherwise report diagnostic results only and refine/repeat
the measurement. Do not use these two previously observed histories for a
population, external throughput or independent quality claim.

## Result: no single foreground category clears the gate

Mistral-7B-v0.1, one teacher-forced request per process, WSL2 kernel
6.6.87.2/ext4 VHD, Threadripper PRO 9955WX, RTX 4090 GPU 0, driver
610.88, torch 2.7.1+cu126. Eight host gate threads; four validation
workers. Prior hardware and binaries: [parent study](MISTRAL_V4_PARENT_OVERLAP.md).

| Warm positions 16–63 | Plain mean / p95 ms | Probe mean / p95 ms | Guest MB/token |
|---|---:|---:|---:|
| C row 16 | 358.85 / 419.30 | 359.63 / 409.11 | 225.03 |
| C row 48 | 334.75 / 369.05 | 343.79 / 383.82 | 201.43 |

Across all 64 × 32,000 logits per row, every new file byte-matched the
historical scores. Same 64 roles per position, range identities, bytes,
native validation counts, parent/child charges and warm guest block reads.
All four processes used 1,594 MiB reserved CUDA memory, at most
3,673,600,000 B peak host memory, no OOM. No new whole-board sample or Q4 run.

Exclusive caller-thread mean ms/token (row 16 / row 48): parent preparation
61.63 / 59.83; queue submit+wait 58.36 / 52.65; native validation
55.06 / 50.06; remaining validation/layout/packing 42.88 / 41.85;
CPU gate operator 35.47 / 34.71; child upload call 27.52 / 27.27.
The rest includes live ranks, queue setup, gate transfer/sync boundary,
parent issue/fence and other transformer work. Parent preparation includes
RAM → pinned staging and bookkeeping, not just memcpy. Its 17.14% / 17.40%
leads both rows but **fails the registered 20% criterion**. Probe mean
overheads +0.22% / +2.70%; no single-category optimization promoted.

Separately, parent/child stream brackets average 52.31 / 27.53 ms on row
16 and 51.35 / 27.36 on row 48. Attention/FFN native launch brackets are
5.17 / 3.71 and 5.10 / 3.72 ms. These are not all model CUDA work.
The caller spends just 3.54 / 3.35 ms inside the parent release fences
(including empty checks); do not infer a 52 ms saving from removing a wait.

For scale: if only queue submit/wait and native digest work changed from
strictly serial to perfectly overlapped, *keeping their service durations
and all other work fixed*, time saved cannot exceed the smaller aggregate:
55.06 / 50.06 ms, about 15.3% / 14.6% of profiled time. Per-role causality
and load imbalance can only reduce this idealized scheduling credit.
Contention or a different implementation may change the durations themselves.
This is not a measured speedup, nor an explanation for the much larger Q4 gap.

Run `run_live_v4_reuse_wsl.sh ROOT D 4 1 service-{plain,probe} ROW`
in the order above, then `audit_v4_service_profile.py D HISTORICAL OUT`.
The [ledger](evidence/mistral-v4-service-profile.sha256) binds new scores
and receipts (raw private profile archive SHA-256
`d1c1c86e36d86bb52d81d708098c19fe2477fa22494877e487185d7c984394cc`).
Portable Mac audit reproduced the WSL report byte-for-byte.
