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

**Result: stop this decoder.** Medians over the four paired rounds, in
milliseconds summed across the seven matrices:

| No-swap host cap | Raw H2D | Wire H2D including offsets | Wire H2D + GPU inflate | Paired copy-time saving |
|---|---:|---:|---:|---:|
| 2 GiB | 2.288 | 1.958 | 575.803 | 0.331 |
| 4 GiB | 2.296 | 1.976 | 575.895 | 0.324 |

The raw path won all eight total-time comparisons. Across paired rounds
the single-stream decompression time available to break even was only
0.291–0.355 ms. The reference kernel decodes a variable-length stream
sequentially per 64-KiB record; it proves device reconstruction, not a
competitive implementation of DEFLATE. Do not integrate or time it in
full-model inference. The smaller wire alone is not a systems win. A
different experiment should screen a parallel, directly consumable
base layout (for example, dense sign bits and short indexed masks for
the upper magnitude bit), counting all indices and retaining a raw
fallback. No change to quantized values, selected pages or active KV.

Hardware: WSL2/ext4 RTX 4090 GPU 0, driver 610.88; CUDA runtime 12.6
(PyTorch 2.7.1+cu126), SM89 kernel built with CUDA 12.9.86 and GCC 12;
kernel 6.6.87.2-microsoft-standard-WSL2. Batch/context do not apply to
the operator clock. WSL suite: 1,295 tests passed. Mac reproduced the
size, GPU correctness and clock reports byte-for-byte. Mac did not time
the GPU. The first clock wrapper failed to resolve the driver tool
inside systemd and emitted no result; it is preserved, not pooled. Both
completed clocks used the preflighted absolute tool path and fresh scopes.

### Reproduce

Use the [evidence pins](evidence/mistral-base-transport.sha256) for
`STAGES_SHA`, each pair of cap receipts and the binary. All three
auditors need only metadata and sealed observations; use the same
directory layout on either machine. `BASE` denotes `transport-base-v1`;
`ANCHOR`, `GROUP`, `MC1` are the three serving pack directories.

```sh
export PYTHONPATH=src:scripts
python scripts/screen_base_transport.py measure "$ANCHOR" "$GROUP" "$MC1" "$CRC_LIB"
python scripts/screen_base_transport.py replay "$ANCHOR" "$GROUP" "$MC1" "$MIDPOINT" "$DOWN_WIRE" "$BASE/stages.json" "$STAGES_SHA"
python scripts/qualify_base_inflate.py audit "$BASE" "$ANCHOR" "$GROUP" "$MC1" "$QUAL2" "$QUAL4"
python scripts/clock_base_inflate.py audit "$BASE" "$ANCHOR" "$GROUP" "$MC1" "$BASE/gpu-v1/clock-v2" "$CLOCK2" "$CLOCK4"
```

GPU commands use `run` with the same first four path arguments plus
`CRC_LIB INFLATE_SO HOST_GIB` in a fresh no-swap scope. Build the
`harpq_base_inflate` CMake target with CUDA explicitly ON. The bounded
implementation follows [the zlib wrapper](https://www.rfc-editor.org/rfc/rfc1950)
and [DEFLATE](https://www.rfc-editor.org/rfc/rfc1951); it is not a new
disk format. Keep the original authenticated packet chain.
