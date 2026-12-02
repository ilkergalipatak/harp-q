# Move mandatory parent H2D off the foreground of optional packet service?

Registered against the accepted io_uring path at `52c6889`, before
measuring. Same WSL2 physical GPU 0, 4/2 GiB zero-swap scopes, packet
placement, live KV, C row 0, 22 serial inputs and six steady-state
positions. No downloads or new text. Three treatments, forwards and
backwards at both budgets: (i) original blocking parent acquisition then
live rank, (ii) same blocking copy but rank before acquisition, (iii)
rank first then enqueue that role's mandatory parent copy on the current
CUDA stream and authenticate/pack the optional leaves on the CPU before
releasing the pinned parent source. Keeping rank first matters: copying
the top indices to the CPU otherwise synchronizes earlier stream work.
No second parent buffer, cross-layer prefetch or change to which experts
or bands are available. The destination's previous and next GPU users
are ordered on one stream. Fence the source on success and on a failed
optional fetch. No skipped checksums.

Require the original per-budget scores and all routes, guest bytes, H2D
bill, per-role SQE/CQE extents, no OOM and the existing allocator cap.
All 64 FFN parents per position must be fenced in the candidate. Extra
witness runs query the event before/after CPU packing; do not use witness
clocks as serving measurements. For adoption at a given host cap require
≥10% reduction in **both** mean and p95 vs the original queued path
in **both** orders. Report the reorder-only ablation separately. A win
at one cap is not a win at both. These pilot clocks alone are not an
external speed or language-quality win.

Independent follow-up registered before its clocks: the queued profile
spent 224–226 ms in optional frame verification/cache handling at 4 GiB.
Try four CPU workers hashing the *already returned* missing frames of one
role and pack directly from that private ring slab. Keep header identity,
both SHA-256 checks, CRC32C, padding and ancestry; on any invalid frame
fall back to the reference prefix decoder on the same receipt. Keep
cache admission all-or-nothing until validation finishes. No extra weight
pool. Test native one-worker vs four-worker on the same code at 4 GiB;
compare four workers to Python verification on the overlapped path at
both caps in two orders. Use the same 10% mean/p95 rule per cap. Run
corrupt-frame tests before timing. Do not credit native verification with
gains already attributable to asynchronous parent DMA.
