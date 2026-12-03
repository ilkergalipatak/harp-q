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
