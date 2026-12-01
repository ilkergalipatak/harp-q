# Mistral MC1: base-only wire across projection families

This is a separate byte-feasibility screen, not a revision of the
[failed down-only codec](MISTRAL_MC1_REPLICATION.md). Before reading any
new compression sizes, fix the workload to the four sealed physical row-256
workers, 2/4 GiB host caps, batch one, three warm steps per prompt. Keep
the 1,008 MiB GPU packet budget and the original slot choices. No new data,
inference, weights, allocation, or quality tuning.

Read stage zero of **all 224 projections** from the serving sources:
original attention and gate, grouped up, trained MC1 down. Reconstitute
each compact payload with the authenticated O_DIRECT reader. Independently
encode each stage as 64-KiB records using zlib level 1, shorter of raw or
compressed, including the same four-byte header per block. Verify every
decoded record equals its input. Require the down-family stage-zero
hashes and block accounts to reproduce the previous screen exactly.

Credit only stage-zero bytes of matrices that actually cross the host to
device boundary in the original decode; **do not** count GPU hits, change
the residuals, or encode the embedding or selected up-pages. Report per
projection family and cap with all twelve original transfer bills intact.
Advance only at ≥5% savings of **total** H2D at both caps. A pass admits
testing an actual GPU decoder and its costs, not a speed claim. A failure
stops this zlib design. Timing awaits an admitted compute path; neither
CPU compressibility nor a copy-only clock measures serving latency.

## Byte result and GPU correctness admission

All 224 bases (28,288 blocks) round-tripped; all 32 MC1 bases reproduced
their prior accounts exactly. The four physical traces agree. Only 123
matrices are streamed: 32 each down/gate/up, 6 each K/V, 7 O and 8 Q.
The 1,577,582,592 base bytes would occupy 1,323,186,663 wire bytes, with
2,226,135,040 other H2D bytes unchanged. Thus **254,395,929 bytes
(6.688%)** of the original 3,803,717,632 bytes are avoidable in the
screen at both caps. This passes the byte gate, not the systems gate.

Freeze the first GPU check before opening GPU outputs. Pick the first
nonresident layer (numeric ordering) for each of the seven projection
families; never replace a failing case. In separate 2/4-GiB no-swap
workers on WSL GPU 0, upload the exact screened record bytes, additionally
charge a uint32 offset per record plus an end offset per matrix, and
inflate on device. Require every byte to equal the admitted compact stage
and all per-stage counts and SHA-256s to match the frozen size report.
Also check raw, stored, fixed and dynamic inputs, a short final block
and rejection of damaged compressed data. Use only authenticated packets.
Do not measure model latency or infer a speedup from this qualification.

Both scopes passed. The first nonresident layers are 0 for down/gate/up
and 4 for K/O/Q/V. The GPU reconstructed **57,933,824 bytes** (884 records)
per cap from 48,553,107 record bytes and 3,564 bytes of offsets. All seven
output hashes and all bytes matched; malformed controls were rejected.
Peak PyTorch reservation was 32 MiB in these operator-only workers.
For all 123 nonresident bases the offset table costs 96,780 bytes per
step; net modeled saving **254,299,149 bytes (6.686%)**. No end-to-end
codec-enabled Mistral forward was run.

## Separate matched operator clock, frozen before timing

Only after replaying both qualified GPU scopes, use new 2/4-GiB no-swap
workers and the same seven cases, same binary and GPU 0. Preallocate both
arms, with inputs already encoded in pinned memory. Raw copies the
original stage to device; wire copies records and offsets, then launches
the qualified decoder on the same stream. One warm-up per arm and case;
four paired measurements per matrix. Raw first in rounds 0 and 3 at 2
GiB, reverse at 4 GiB. Record CUDA-event H2D and total time; verify the
output SHA after each measured arm outside its event span. No disk I/O,
host compression, model compute or D2H verification in the timed span.
Advance this binary only if the sum of the seven wire operator times
beats the sum of the seven raw times in every round at both caps.
Report per-cap paired sums, including negative results. These are seven
operators, not a token or a speed limit on other decoder implementations.
