# Does the cold-prefill opportunity exist in the same Mistral run?

Registered from the [default-ticket study](MISTRAL_DEFAULT_PARENT.md):
the earlier 653–664 ms estimates join two different observations.
Do not optimize from those numbers alone. No new model, device or text.

Run one instrumented, unchanged default-allocator E graph, warm history 4
and measure 40/41, under the same no-swap and board limits. Trace all
160 common projection requests in each cold prefill. Record the original
direct read (actual fd/offset/size/buffer), original SHA and real GPU/RAM
cache admissions, not the just-planned tier. Before expanding each of
32 down projections check the first and last 32 GPU bytes against the
still-owned authenticated source. Fence its actual expand. The two
readbacks and the fence are observer costs, not features to time.
Require the exact hardware H2D bytes, two physical edge readbacks,
and the consuming expansion in order before scratch reuse, with all
32 same-layer opportunities exclusive. Require default E's full scores
and KV, same extents and H2D ledger for **all 18** measured forwards,
no extra measured guest reads and no high/max events.

For each measured prefill sum, layer by layer, the smaller of **its own**
authenticated down-read time and **its own** first-base-verified to
last-middle-verified window. Require >5% of the matching uninstrumented
E nine-forward duration on both histories and at most ±10% perturbation
in each profiled prefill vs its archived uninstrumented prefill before
funding a same-layer scheduling trial. Data integrity or ownership failure
blocks scheduling even with a large opportunity. No fitted clock offset,
discarded layer, accelerated read or performance claim from this probe.

## Fence-only observation: retained rejection

WSL2, first physical GPU 0, RTX 4090/610.88, torch 2.7.1+cu126,
16-token prefill + eight single-token teacher-forced decodes, batch one,
TF32 off, default glibc. Both histories matched full scores, active KV,
guest bytes (23,234,347,008/request), H2D (52,876,541,952 B total) and
the measured extent multiset. Board 2,552 MiB, host 1,531,711,488 B,
zero high/max. All actual first-use admissions and pre-expand edge
values matched. Same-run coverage 654.18 / 656.07 ms vs 559.13 /
566.16 ms floors; prefill perturbation +3.54% / +0.32%. But **0/32
physical chains qualified in each history**. All 64 named device
expand kernels started in the expected individual lease; their recorded
ends exceeded the CPU event-return stamp by 1.90–12.40 µs (median 9.30).
No clock correction and no speed trial from this sample. This does not
establish premature overwrite; nor does a CPU-side fence prove the
observed device timestamp belonged inside that stricter interval.

Original leaf `parent.kTHyEV/cold-own.YTimKp`; [fence-only receipts](evidence/mistral-prefill-fence.sha256).
For replay, use the original source revisions and default-ticket
environment, cd to that leaf, and run `bash replay_cold_prefill.sh replay`.

**Next diagnostic, registered before its run:** add one actual
8-byte device-to-host read of the first two **expanded FP32 weights**
per down projection **after** the consuming kernel. Independently
decode those scalars from the authenticated source block. Keep the
original physical H2D/packed-edge/expand gates, including its end
before the CPU release marker. Also require a unique physical 8-byte
readback ordered after that kernel and before the next common direct
read (forward end for the last layer). Preserve all original numerical,
resource, opportunity and perturbation gates. No extra measured
guest read and no new warm history. No post-hoc clock offset.

## Expanded-output witness: 64/64 chains qualify

Fresh instrumented E scope, same environment and admissions. Both
prefills had **32/32** physical chains. Each contained the correct-size
H2D, two 32-byte packed edge readbacks and one consuming GPU `emit`.
Its recorded end preceded the CPU release marker. The next device event
was the 8-byte expanded-output readback before the next common read (or
forward end for the last projection). The two returned FP32 words were
byte-identical to the independent first-block decoder: 16 Q4_K and 16
Q6_K down projections per history. These small edge/word checks bind
the transfer to its source and consumer; they do not hash every expanded
matrix. The separate full-score and active-KV oracle still passed on
all 18 measured forwards. Same direct extents, 23,234,347,008 guest B /
5,888 calls per request, 52,876,541,952 physical H2D bytes over the two
requests. Peak board 2,552 MiB, peak charged host 1,533,030,400 B, no
high/max events; GPU 0 sampled idle after release.

| History | Actual down read + check (ms) | Of which preadv / SHA (ms) | Same-run per-layer minimum sum | 5% floor (ms) | Prefill observer change |
|---|---:|---:|---:|---:|---:|
| 40 | 713.11 | 212.05 / 499.97 | 654.86 ms (5.86%) | 559.13 | +4.29% |
| 41 | 715.03 | 211.25 / 502.73 | 656.98 ms (5.80%) | 566.16 | +1.15% |

Each prefill actually admitted 16 down tensors to GPU (649,592,832 B),
seven to owned host slots (261,488,640 B) and nine to neither
(388,104,192 B, consumed then discarded). **The screen passed, not a
latency trial.** In particular, the roughly 500 ms spent verifying bytes
is required work; an early read would have to overlap it without omitting
integrity checks or slowing the foreground by that much. The prior
external result remains −4.64%, below the registered >5% threshold.

Reproduction: use the frozen default-parent environment with `PC` set.
Create a fresh direct child of PC and copy the checked-in observer,
launcher, replay and audit scripts, `prefill_ownership.py` and
`test_prefill_ownership.py` into it. From there run
`bash launch_cold_prefill.sh`, then `bash replay_cold_prefill.sh seal`,
`test` and `replay` (as separate arguments to that replay script).
Original leaf `parent.kTHyEV/cold-out.r8dV25`; [receipt identities](evidence/mistral-prefill-output.sha256).
Both physical reports replayed byte-for-byte on WSL. Three focused WSL
tests passed. Mac: 1,913 Python tests discovered (38 explicit skips),
15 native tests executed, 20 platform skips; demo passed.

## Next scheduling experiment, not yet measured

Compare unchanged default E with two matched versions of the same cold
down-projection loan: one starts at demand and one starts only after
the first base group of the **current layer** has been authenticated.
Reuse the existing common buffer/worker and unchanged GPU/host cache
plans. No fetch for a resident item, no lookahead into another layer,
no new scratch allocation and no changes to decode behavior. Validate
generation, extent, seal and actual admission tier; drain on failure.
Require corruption/short/stale/reuse negatives, real windows/leases on
both histories, score/KV, H2D, guest bytes and budget gates before
starting clocks. For a passing pair, use the original counterbalanced
12-cell plan, >5% median request reduction, ≥6/8 wins and non-worse
decode p95 against **both** controls. Report prefill and decode
separately; decode is a negative control, not credited speculative work.
An internal pass earns a fresh native comparison, not automatic
cross-family promotion or access to the publication quality reserve.
