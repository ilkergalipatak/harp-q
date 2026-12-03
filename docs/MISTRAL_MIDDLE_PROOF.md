# Early middle-stage authentication in streamed Mistral

Protocol fixed before the first GPU run. Use the unchanged one-group
read pipeline, full hybrid Mistral, WSL physical 4090 GPU 0, same 29
host cache entries, 1,472/1,536 MiB cgroup, no swap and 2,560 MiB board
and allocator gate. No weights, precision changes or quality reserve.
Control B is the previous ahead path; S and E both pay for the same new
proof worker with two-thread native verification. S submits the middle
check at demand, E after verified base ownership, before its consumer.
Neither may publish the middle before join. Trace release, demand,
native check, admission, copy and alternate-slot reuse. Charge all
worker memory to the same scope. Stale or corrupt results must fail.

First use separate guarded S/E witnesses on two rows (18 measured
forwards per arm) and the real direct-read failure fixture. Require exact
physical read identities, actual H2D totals per step, raw scores and KV,
all resource bounds and observed earlier execution before opening clocks.
Measure independent processes in order B/S/E, E/S/B, S/E/B, B/E/S;
rows 40–47, warm row 4, batch one, 16 prefill plus eight decode tokens.
Each comparison must beat its matched control by >5% on median sum of
nine forwards, win ≥6/8 requests and not increase pooled decode p95.
Only if **both** pass, open fresh interleaved native Q4_K_M controls and
fresh E repeats. Otherwise keep B and record the negative result. No
promotion to an independent model or a second language-quality sample.

## Qualification on the RTX 4090

Both guarded processes passed (rows 40–41, one warm row, 18 measured
forwards per arm); peak board 2,552 MiB. The file/offset/byte multiset
and actual CUPTI H2D bytes at each forward matched the sealed read-ahead
witness (52,876,541,952 H2D B/arm). Raw logits and per-step active-KV
identities matched. Each middle proof followed its own verified base,
was joined before owned-byte publication, and completed before slot
reuse. All 7,168 decode groups started before demand in E, zero in S.

| Mean wall ms/decode, two guarded histories | Serial proof worker S | Early proof worker E |
|---|---:|---:|
| Inside the native middle proof | 146.95 | 171.56 |
| Part of that proof executed before middle demand | 0.00 | 100.71 |
| Demand to successful proof join, including dispatch if serial | 182.13 | 87.85 |
| Part of the proof overlapping actual GPU activity | 0.00 | 58.07 |

These intervals overlap; do not sum them or infer a serving speedup.
A separate real O_DIRECT fixture tested healthy data, EOF, an altered
base, an altered middle, a previous/wrong generation and a substituted
buffer in both modes. Only healthy trials published bytes; pending
checks were joined even on abort. Corruption was injected in process
memory, never into model files. No new weights or held-out rows.

## Conditional follow-up: a read-only ownership profile

If E misses either internal gate, profile **B**; if E passes internally
but misses the fresh external gate, profile **E**. Do not profile over
another benchmark. This follow-up does **not** enable more prefetching:
it tests whether an already demanded MLP down-projection could borrow
the existing common-file staging buffer while its own layer streams its
14 coupled groups. In particular, a checked common read returns a
memoryview, not an independently owned tensor. Moving it earlier without
proving exclusive ownership until H2D completion would be incorrect.

Use the sealed common index and actual read addresses on both guarded
arms. Reject an intervening common-file read, a different-layer match,
a missing coupled group, a duplicate down read, or any newly introduced
miss. Do not target prefill. In one additional two-row witness of the
qualified control, observe the actual common read, SHA call and upload;
check the complete read address ledger, H2D per forward and state again.
For every proposed decoder miss, require the correct H2D byte count to
start **and finish** within its owned upload interval, no ambiguous DMA
crossing, and the preceding shared-buffer owner to be finished before
the proposed release. Reject a timing diagnostic perturbed by >10%
against this control's two uninstrumented rows. A positive ownership
screen is permission for a later A/B, **not** a predicted performance
improvement or permission to prefetch absent residuals/experts.
