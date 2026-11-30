# Can the paired Granite reader authenticate each trained frame in one SHA pass?

Conditional follow-up to [the phase profile](GRANITE_PHASES.md). Do not
time a new deployment unless validation dominates the host partition in
both budgets and the new worker passes the controls below.

1. Enroll the immutable HQGP1 model offline. Check the fixed inventory,
   original stage SHA-256, version, matrix/row/stage, full parent chain,
   payload SHA-256 and CRC32C, declared geometry and all padding. Only
   then publish a separately pinned `HQGF0001` table: eight-byte magic,
   32 raw bytes of the source inventory digest and 32-byte SHA-256 of
   every entire padded frame, in layer/expert/projection/stage/stripe
   order. 1,572,904 bytes; no weights, activations or precalculated routes.
2. Keep the normal reader. An opt-in reader may replace redundant hash
   traversals **only for this enrolled identity and a pinned table**. It
   must hash all bytes of each demanded frame before H2D and match the
   corresponding entry, validate actual incoming dependency against the
   held parent, maintain CRC32C, and preserve prefix fallbacks. No trusted
   path name, per-token integrity disable, speculative expert read, or
   worker-side scan of the whole model. Report the table as host memory.
3. Test full prefixes and W6→W8 suffix against the incumbent reader on
   actual trained data. Reject a wrong seal, swapped frame, invalid
   identity/parent, body/header/padding corruption. Preserve the existing
   missing base and optional suffix behavior and direct I/O counts.
4. Qualify the candidate against the incumbent's own prompts at both real
   caps, with diagnostic clocks off, before timing. Every score bit, route,
   selected read range, byte and generated ID must match. Count admission
   costs separately. Existing failed deployment gates remain recorded;
   only a separate counterbalanced clock can establish a speed gain.

The table is **not** publisher authentication. It is valid only for
trusted enrollment against previously verified model identities. A
self-supplied table and its self-supplied hash are not sufficient.

## Result: certified lookup preserved the full native execution in both budgets

Enrollment reopened all 768 trained HQGP1 files (1,484,783,616 bytes);
6,144 original stages and 49,152 padded frames passed. The native worker
pins the resulting 1,572,904-byte table in code. It checks each demanded
frame's SHA-256, the actual held parent, row/identity/geometry, CRC32C and
padding before exposing the compact body. This does not require scanning
unselected experts at runtime. The original reader is still the default.
Separate GCC 12 direct-I/O controls tested W2/W4/W6/W8, suffix-only,
fallback and corruption on private copies, including a swapped pair of
whole frames and a false certificate. Original trained files were unmodified.

Four fresh WSL2/ext4 GPU 0 scopes, RTX 4090, driver 610.88, CUDA 12.9.86,
GCC 12 / SM89. Phase logging off. Two 10-request waves per budget: two
warm-ups then eight scored, batch one, 16 prompt + 16 continuation
positions. At **each** budget all 256 scored generated IDs, 512 complete
score rows (49,152 entries each) and 12,288 ordered layer routers matched
the qualified decoder. The scored, routed projection traces and every
direct read count/range also passed; warm-up histories were checked too.

| Budget, host / tracked device (MiB) | Decode reads | Guest file / expert H2D bytes | Max host / tracked device bytes |
| --- | ---: | ---: | ---: |
| 224 / 288 | 42,567 | 63,414,829,056 / 62,556,930,048 | 234,881,024 / 290,611,312 |
| 384 / 320 | 37,405 | 53,362,753,536 / 58,532,659,200 | 319,709,184 / 321,282,160 |

These read and transfer counts are **unchanged** versus the paired
incumbent: the intervention changes validation, not what the router
requests. Both tight scopes reached the host cap; zero swap and OOM.
Tracked device allocation is not a measured total-client VRAM limit.
Measured old-prompt qualification durations are not a speed result.

Enrollment `01c5fbb`, worker `6cd4fde`, auditor `89b6c57`, WSL
`context32-v1/frame-cert-v1`. Replay with `PYTHONPATH=src:scripts python
scripts/audit_granite_cert.py CONTEXT STUDY LEDGER_SHA`. Mac independently
replayed the new binaries, table, controls, logs and period records using
the 12 already sealed score/route/I/O contents that matched the new
digests. The [report bytes match WSL](evidence/granite-frame-cert.sha256).
Next: [independent new-prompt timing gate](GRANITE_CERT_CLOCK.md).
