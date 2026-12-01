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
