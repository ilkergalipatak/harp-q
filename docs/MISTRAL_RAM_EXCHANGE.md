# Can retaining verified base/middle groups beat retaining common tensors?

This placement pilot follows the [optimized GPU trace](MISTRAL_FRESH_VERIFIER.md).
Register one exchange before reading the candidate clocks. No downloads,
new language data, precision change, extra tier or new serving default.

* Use the existing 29 common RAM extents (400,490,496 B). A recipient
  is a **whole coupled group**, including all eight base and middle
  stripes (3,735,552 B). Each common donor and each recipient is used
  once per forward. Never charge a GPU terminal hit as a saving here.
* Select the largest exactly exchangeable subtotal of the 29 extents;
  ties: fewer donors, then earlier donor indices in execution order.
  Choose the same number of bytes of complete groups, at uniformly
  spaced group indices in the existing traversal, without inspecting
  prompts, per-group timings, or quality. Reject if no nonzero exact fit.
* Cold: fetch, validate both stages under the same C++ verifier, own the
  bytes once, admit only the complete pair. A request-local hit must still
  enforce base then middle for the same row. The GPU terminal transition
  must retain its existing parent dependency. Empty both tiers between
  requests. Charge the old/new common, residual, scratch and immutable
  ownership to the same limits; no active KV storage.
* Common and coupled bytes should cancel **for every forward**, including
  prefill and the transitions on decode steps 3 and 7. H2D and terminal
  use are unchanged. Test actual calls, hits, signed byte deltas, caps,
  complete vocabulary scores and all active KV against the sealed control.
* If feasible, run two-thread control vs exchange on GPU 0, same inputs
  40–47, 16+8, warm row 4, four independent pairs (A/B, B/A, A/B, B/A).
  A earlier is the unmodified path. No CUPTI during clocks. Same
  1,472/1,536 MiB host, no swap, 2,560 MiB GPU allocator/board guard.
  Keep only as a candidate if exact correctness and all budgets pass,
  >5% shorter median nine-forward sum, ≥6/8 wins, and non-worse pooled
  decode p95. A failed physical sentinel stops timing until diagnosed;
  never tune on failed rows or reuse a partial cell. Native Q4 from the
  parent panel is **historical**, not another contemporaneous baseline.

The sealed feasibility screen selected 369,819,648 B: 22 donors for 99
groups, leaving seven common extents (30,670,848 B) in RAM. No weights
or GPU clocks entered the selection. Before looking at candidate timings:
if all eight candidate/control cells qualify for correctness and caps
(regardless of speed), collect one **separate untimed evidence pair** on
block 0. Record the fd, offset and returned byte count of every preadv in
each measured forward and CUPTI's actual H2D bytes. Reconstruct the exact
donor offsets from the sealed common index and the recipient offsets from
the group layout. Assert the signed multiset change contains precisely
these extents, not merely the same total bytes or number of calls;
assert unchanged actual H2D bytes. Timings with this observer are never
pooled into the A/B or used as external performance evidence.

## Serving-clock result: reject this placement

All eight independent processes qualified at the registered caps. For
each arm, all eight measured histories (72 forwards), plus the warmups,
matched the sealed C++ raw score file and all stepwise KV digests. No
model, precision, or language-quality change was being tested.

| Metric | Current common RAM | Equal-byte exchange |
|---|---:|---:|
| Median sum of nine forwards (s) | **16.537** | 16.696 |
| Decode mean / median (ms) | **1,686.61 / 1,680.30** | 1,712.32 / 1,714.49 |
| Pooled decode p95 (ms) | 2,087.27 | **2,052.03** |
| Actual guest read bytes/request | 23,234,347,008 | 23,234,347,008 |
| Actual direct read calls/request | 5,888 | **5,272** |
| Sampled board peak (MiB) | 2,538 | 2,538 |
| Maximum lifetime host cgroup peak (B) | 1,495,928,832 | 1,512,878,080 |

The candidate lost **all eight** paired nine-forward comparisons
(+0.42% to +1.63% per input, +0.96% on medians). P95 improved 1.69%,
but did not rescue the joint gate. Identical persistent host payload
is not identical process memory: actual peak host usage rose 16.16 MiB.
The 616 calls removed per request (−10.46%) did not reduce read bytes.
Do not generalize this to every possible placement or interpret a guest
read as a physical NAND read. No change to the default or an external
speed, quality or cross-family claim. [Exact donor/recipient layout](evidence/mistral-ram-exchange-layout.json);
[primary identities](evidence/mistral-ram-exchange.sha256).

### Physical witness: keep the rejected recording

The original control/placement witnesses both passed full-score, KV and
budget checks. The **paired CUPTI result was rejected**. On the candidate
three kernel records straddled a CPU forward end by 88,618–597,898 ns;
one fill kernel straddled a start. None was a memcpy, but the registered
join rejects **any** crossing. The observer cannot decide ownership of
those events from timestamps; do not clip them, ignore non-copy records,
or retrospectively expand the windows.

Repeat from a fresh directory using independent quiet intervals: after
the preceding device synchronization, wait 10 ms on each side of the
observer's opening stamp, and after the synchronized forward, 10 ms on
each side of the closing stamp. Record the six actual monotonic stamps;
audit both margins on both edges (≥10 ms), the original worker window,
every actual event boundary and every byte as before. These observer
windows and the new runs are never serving latency. The first failed
recording remains reproducible in `addresses.MGoqAS`:
[original trace and fault-witness identities](evidence/mistral-ram-exchange-first-witness.sha256).

The independently isolated repeat **passed** the strict join in all 18
forwards per arm. Both prefills had identical physical read multisets.
For **each** of the 16 decodes the signed difference was precisely the
22 registered common donor extents added and the 99 specified coupled
extents removed (352 added, 1,584 removed across both requests); no
other fd/offset/length changed. CUPTI counted **52,876,541,952 H2D B**
per arm over the 18 forwards, identical step by step to the ledger.
Private leaf `addresses.MGoqAS/guarded.kWBaEK`;
[accepted physical evidence identities](evidence/mistral-ram-exchange-guarded.sha256).
Both accepted reports and the fault witness replayed byte-identically;
the first witness separately reproduced its expected rejection.

In an independent WSL CPU-only fault witness, O_DIRECT returned one real
3,735,552 B recipient (row 1520). The pinned two-thread verifier plus
request cache rejected separate in-memory changes to the middle payload,
middle CRC, middle SHA and base parent link. Nothing was partially admitted.
With intact inputs both returned stages remained exact after scratch-buffer
reuse, and a subsequent RAM hit issued no read. No model file was modified.

## Next decision

Keep the original 29 common tensors in the RAM tier. Instead of exchanging
the same bytes again, test one **in-order coupled-group lookahead**. This
targets the earlier 729 ms/decode of coupled reads and checks with no
observed GPU activity. It is a hypothesis, not a speed estimate. Use
the same extra aligned staging slot and host cap in both the serial and
lookahead arms. No speculative terminal or next-token read; no cache
credit until authentication and ownership transfer finish. First prove
matching fd/offsets, failure propagation, no outstanding request at
budget transitions, unchanged scores/KV and exact H2D. Then time only
qualified arms. Do not use this negative placement result to open a
language reserve or transfer a speed claim to Marian/Granite.

## Reproduce on the private WSL fixture

Use the [parent environment and import map](MISTRAL_FRESH_VERIFIER.md#replay-and-provenance);
`FR` is the completed eight-request panel, `OP` its optimized CUPTI child.
Continue with physical GPU 0 only, no new weights. Use separate fresh
directories `EX` and `AD`; do not reuse cells after a failed launch:

1. Stage `ram_exchange.py`, `exchange_receipt.py`, `screen_ram_exchange.py`,
   `run_ram_exchange.py`, `audit_ram_exchange.py` and `launch_ram_exchange.sh`
   in `EX`. Prepend `EX` to the parent import path, preserving the frozen
   FR runners and two-thread C++ library. Run from EX, with the archived
   variables exported: `"$py" screen_ram_exchange.py > design.json`,
   then `bash launch_ram_exchange.sh`. It recomputes the design before
   the first launch. Reproduce the combined report with
   `"$py" audit_ram_exchange.py "$EX" "$FR"`. All cells include one
   unmeasured warm row; each includes two **different measured** histories.
2. Only after all eight scopes qualify, stage `exchange_addresses.py`,
   `observe_exchange_addresses.py`, `audit_exchange_addresses.py`,
   `witness_exchange_faults.py` and `launch_exchange_addresses.sh` in AD.
   Prepend AD to the preceding path. Export `AD EX FR GQ SP RC py`; run
   `bash launch_exchange_addresses.sh` there. The trace library and
   whole-model weights are unchanged. Repeat `"$py" audit_exchange_addresses.py`
   to re-read the raw traces. For the isolated repeat use a **new** AD
   directory, stage the guarded observer and auditor there, and set
   `HARP_EXCHANGE_GUARDED=1` in the launch environment. Run
   `"$py" witness_exchange_faults.py` outside
   timing to check that neither damaged data nor a bad proof enters RAM.
3. Both arms use hybrid Mistral-7B-v0.1 at the high endpoint, batch 1,
   driver 610.88, RTX 4090, WSL2 6.6.87.2/ext4, Threadripper PRO 9955WX,
   Torch 2.7.1+cu126, FP32/TF32 off, identical C++ verifier threads.
   Scores, KV signatures and raw I/O/device logs stay on WSL. The audit
   compares with the pinned native-independent HARP state and the complete
   raw score file, not just generated IDs. The primary forward clock
   includes the HARP budget switch and argmax, not end-to-end request startup.
