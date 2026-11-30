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
