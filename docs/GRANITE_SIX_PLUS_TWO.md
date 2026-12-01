# What is four-stage packing buying on a W6/W8-only workload?

Register before building the alternative or opening the pending compact
timings. The compact-vs-framed clock answers a **reader** question. A
single interleaved W8 bank and two independent W6/W8 banks are not the
only alternatives: a two-level representation is a stronger control on
this particular trace. Use the existing independently packed flat W8
codes and their group32 scale words, not HARP's four-stage files.

- Split each unsigned sign/magnitude byte into its high six bits and low
  two bits. Store scales once, pack four high codes in three bytes and
  four low codes in one. Per expert, keep input/output W6 bodies first,
  then input/output two-bit tails. Use the existing 1024 × 1024 and
  1024 × 512 shapes (no per-group padding). This is not a new quantizer.
- Require exact equality of the W6 base with the independent trained
  flat W6 image and exact reassembly of the flat W8 bytes, including
  sign/zero and scale words, for all 1,536 matrices. Authenticate
  every reference file against its prior enrolled SHA-256 and CRC32C.
  Keep any new images outside Git; no model download or calibration.
- Replay the two sealed 64-position cohorts at both existing caps.
  Independently price each requested projection by retained tier and
  desired width; compare to the **observed** HQGC0001 native receipts,
  including host-resident prefixes that still require H2D. Report
  separate full-stream and scored decode costs. File opens, byte ranges
  and DMA for the alternative are a model, not hardware measurements.
- If the two-level bank matches the four-stage expert payload on disk,
  file traffic and H2D on every request, withdraw any claim of a unique
  W6/W8 traffic advantage for four stages. Two/four-bit file prefixes
  remain a genuine capability difference, but this workload does not
  use them. Index overhead, integrity checks, GPU kernels, latency,
  translation quality and PPL are not established by a byte identity.
- No WSL bank scan, transfer or comparator job while the active GPU
  clock is running. Only use the Mac's sealed prior records until the
  existing WSL clock has ended. Do not change its rule based on this test.

## Sealed traffic replay

From the independently sealed quantized routes and fixed slot maps, the
Mac repriced **245,760 projection requests per arm** (10 × 64 × 24 ×
8 × 2). Each request resets its private cache. The independent two-level
tape matched every native four-stage depth, expert, tier, file byte and
H2D byte, as well as every position's open/read counts, byte total and
sum of offsets. The WSL worker observed the four-stage arm; the two-level
arm in the following table is **modeled**, not a second hardware run.

| Panel / host–engine cap (MiB) | Decode paired reads | File MiB / decode | H2D MiB / decode |
|---|---:|---:|---:|
| Regression / 224–288 | 64,042 | 205.65 | 233.52 |
| Regression / 384–320 | 56,315 | 173.25 | 219.22 |
| Confirmation / 224–288 | 64,080 | 205.33 | 233.68 |
| Confirmation / 384–320 | 56,456 | 173.43 | 218.31 |

Each cell excludes the two warmup requests and 16 prompt positions, for
384 decode positions. With an identical W6 cache, both layouts need the
same 393,216-byte W8 suffix. The 6+2 layout's first addressable prefix
is 1,277,952 bytes per cold expert pair. A four-stage reader can stop
at 491,520 or 884,736 bytes on a W2 or W4 request; neither occurred in
these traces. Those lower depths would need separate quality and serving
validation. We do not credit their theoretical byte saving to this run.

## Trained bank result and decision

After all eight clocks closed, WSL wrote and reopened 768 two-section
expert files. Every flat W6 base and reassembled flat W8 image matched
both enrolled digests (CRC32C and SHA-256) for all 1,536 projections,
covering 1,207,959,552 scalars. Total expert file length: **1,283,457,024
bytes (1,224 MiB)**, the same as the four-stage compact expert bank.
The alternative additionally has a 518,114-byte research JSON index
including per-projection audit digests. It has no deployed native index,
timed decoder or measured 6+2 device peak. This does not imply equal
metadata, physical filesystem allocation, energy or wall time.

**Withdraw the unique W6/W8 payload/traffic claim.** On this workload
two levels suffice for identical precision images, bank length and
modeled traffic. The measured full-model latency comparison is only
[four-stage compact vs certified framing](GRANITE_FLAT_CONTROL.md#result-compact-ahead-saves-file-bytes-but-loses-the-latency-clock);
do not combine its times with the unmeasured two-level worker.

WSL `flat-control-v1/split62-control-v1`. Mac verified the section
chains and enrolled reconstruction digests against its existing flat
control manifest; the actual full bank reread took place on WSL. Mac
and WSL produced identical traffic, enrollment-audit and independent
clock reports. WSL: 1,365 tests without skips. Reproduction commands
(hashes from the [evidence ledger](evidence/granite-six-plus-two.sha256)):

```sh
python scripts/granite_six_plus_two.py enroll FLAT_DIR CRC_SO FRESH_BANK
python scripts/granite_six_plus_two.py audit FLAT_DIR/images.json BANK/index.json RECEIPT RECEIPT_SHA
python scripts/granite_six_plus_two.py price CONTEXT32 COMPACT_SERIAL_DIR
```

## Next discriminator: lower precision only when it avoids file I/O

Freeze a single candidate before evaluating eligibility: keep the
top two selected experts at W8 as before; only allow the last two in
router order to use W4 when their immutable slot assignment is **disk
only**. Keep W6 otherwise, including first touches that will retain W6.
This never changes cache installation. First screen the existing two
cohorts and both placements at fixed routes, before any language run.
Require ≥5% less modeled expert file traffic on scored decode steps at
each of the four cells vs the 6+2 control's W6 minimum file prefix,
with read counts unchanged. If this fails, stop the candidate rather
than increasing its quota on these cohorts. If it passes, register a
separate development quality trial with live routing and fixed histories;
do not infer quality, latency or live-route savings from this screen.
