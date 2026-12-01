# Separate progressive loading from expert selection on Granite

Prospective mechanism control, not a new external recipe or language test.
The external Q8 comparison and the mixed W6/W8 quality decisions remain
closed. An engine can select only the routed experts **without** reading
progressive residual files. Compare three ways to deliver exactly the
same per-expert W6-midpoint or W8 weight to CUDA. No changes to HARP's
production pack, rank, precision, or sampling; no new downloads.

* **Progressive:** authenticated HQRG3201 base and necessary suffixes,
  stripped to compact bytes before upload, using the actual existing reader.
* **One flat bank:** contiguous interleaved sign/magnitude W8 codes and
  group32 FP16 scale words. Load W8 for every routed expert, mask the
  low two bits on the device if W6 was requested. This is not all-W8
  arithmetic. Keep the sign bit even on zeros.
* **Two flat banks:** store complete independent W6 and W8 projection
  images. W6 groups of four six-bit codes occupy exactly three bytes;
  no padding between groups. Read only the requested version. One
  authenticated, 4096-aligned extent per projection for both flat
  controls; SHA-256 and CRC32C for each version in a sealed sidecar.
  Report sidecar sizes separately; count both versions' storage even
  though only one is read. No untargeted expert payloads or warm slots.

Build flat weights only from the authenticated publisher expert tensors.
Before running the GPU, round-trip both widths for **every** scalar in
all 1,536 expert matrices versus the existing independent FP32 numerical
midpoint formula, comparing raw words including signed zero. Seal the
sidecar before loading any flat payload on the GPU. All source and
comparison artifacts stay outside Git.

Take the first scored request (index 2 after the two warm-ups) at its
first decode position (index 16) from **each** sealed native 64-position
roster; use the tight serial worker. Verify the original qualification,
route bytes and identities. Each position has 24 layers × eight selected
experts × two projections, W8 for the first two ranked experts, W6 for
the other six. Three separate offline GPU-0 workers receive the same two
route positions and only their own representation. No publisher weights,
oracle matrices, or model outputs mounted. Read by Linux O_DIRECT,
validate before GPU upload, hash reconstructed BF16 words on each call.
Require all 768 output hashes in each arm to match the progressive arm,
and reconcile actual requested files/bytes and copied device payloads
with the independent geometry. Report whole-bank storage and zero-retention
traffic separately. Invalid hashes, missing files or partial direct
reads invalidate the control; this is **not** fallback behavior for the
production progressive pack. No cold-cache filter flushing.

A claim of fewer cold-file bytes due to progressive coding alone requires
fewer expert file bytes than **both** non-progressive controls. A footprint
advantage requires comparison with both one-bank and duplicate-bank storage.
These are direction comparisons on fixed geometry, not sampled latency.
Do not call this a full model run, actual cache hit rate, NAND measurement,
latency improvement, or an external-engine win. For a serving claim,
qualification under real cache budgets and full-model clocks are still needed.
