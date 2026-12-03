# Exact Q4_K endpoint in the same down-projection packet geometry

Price and identity screen following [the canonical packet study](MISTRAL_PACKET_QUALITY.md).
Reuse the [existing packed high/low Q4_K transform](MISTRAL_Q4_ENDPOINT_PRICE.md)
on the *down* matrix actually substituted in the live graph. This is a
private two-prefix branch, not a change to HARP-Q v2 or a complete
four-stage codec. No new weights, text, calibration or recompression search.

Freeze the same 32 × 2 chunk geometry (60/52 adjacent 128-column tiles
by 128 outputs). Q4_K needs contiguous 256-input superblocks, so adjacent
tiles cannot be purchased independently. Per chunk build a real aligned
coarse frame (scale/min + high 2 bits, existing zlib level 6, inner slices
of up to 2048 superblocks) and a separately aligned low-plane frame. Bind
matrix identity, chunk, stage, block count, payload length and SHA-256;
child must bind the complete parent frame SHA-256. Count index bytes as
additional metadata. Require all 64 parents to be usable without opening
the child file, and all 64 fully purchased chunks to reconstruct the
original 33,030,144 bytes and the prior full decoded FP32 tensor digest.
Record actual parent/full aligned file bytes vs the original 30/45 MiB
per-call ceilings. A price pass is not live I/O, a speedup, or a quality
claim below the full endpoint. If full purchase is too large at 30 MiB
but fits at 45 MiB, reserve the partial-child question for an explicit
equal-byte, frozen-map held-input experiment. Never call it a 30 MiB win.

## Follow-up registration, after price but before partial-map fitting

The complete frames plus cold catalog need 32,219,136 B: 761,856 B
over 30 MiB, within 45 MiB. Fix the existing catalog and both frames
unchanged. Charge the full aligned catalog at *each* call, even if a
runtime might retain it. Fit on history 4 only, choose either coarse or
paid per chunk; optimize exact BF16-output SSE on pairs of chunks with
all 64 parents mandatory. At 45 MiB always buy all children. At 30 MiB
also evaluate the fitted map rotated by one output strip as an equal-byte
non-fitted control (physical child sizes for a given side are constant).
Freeze before evaluating 0–3 and re-use the same disjointness rule.
For a **live partial-map** study require frozen vs rotation and vs canonical
W4 to improve on each history, and pooled error no larger than 1.10 ×
the Q4_K anchor. These known development histories are not publication
confirmation. Actual selected-only buffered reads in the offline verifier
must agree with the bill. Keep GPU throughput, per-token physical disk
reads in the model and downstream language scores out of this test.

### Separate cold-to-warm resource witness

After the partial map's quality veto, keep its *first call only*, and
never pre-read or preload. Among low planes already purchased on that
call, retain the shortest, ties in chunk-ID order, stopping as soon as
the next full endpoint fits 30 MiB. Cap retained framed bytes at 848 KiB;
use 512 KiB aligned source staging separately. On every later call request
the complete endpoint. Validate 4 cold cache resets × 10 real projection
input slices via actual WSL ext4 O_DIRECT + preadv, with a separately
padded and read 12 KiB catalog charged each time. Abort before an over-cap
read. The numerical consumer in this resource witness is CPU; held inputs
and the Q4_K reference outputs come from the full GPU graph. Not an
in-graph cache, free memory, or proof later tokens undo earlier KV drift.

## Measured storage and partial-map quality

| Contents | Aligned weight bytes | With cold catalog |
|---|---:|---:|
| 64 parents, no low file opened | 17,264,640 | 17,276,928 |
| All 64 parents + all 64 children | 32,206,848 | 32,219,136 |
| All 64 parents + 60 fitted children | 31,338,496 | 31,350,784 |

11,029 catalog bytes round to 12,288 B. The 64 full restores reproduced
both the original packed SHA-256 and the complete previously verified
CUDA expansion digest. This is an existing Q4_K endpoint reconstructed
exactly, not a claim that HARP-Q invented its quantization.

On the four GPU-captured histories (96 inputs), pooled projection errors:

| Same-matrix development comparison | Relative L2 vs BF16 |
|---|---:|
| Prior canonical W4, 30 MiB of aligned data | 19.5151% |
| New fitted 60 children under 30 MiB including catalog | 10.4085% |
| Same price, four omissions rotated by one strip | 10.3498% |
| Complete recoverable endpoint | 6.9499% |
| Actual deployed Q4_K projection | 6.9499% |

Both partial plans beat canonical W4 on each history; the fitted plan
lost to the rotated plan on **all four**. Its error was 1.498× Q4_K,
above the 1.10× gate. Do not promote this layout as a learned selector
or as equivalent to Q4_K at 30 MiB cold. The full weights are bit-exact;
CPU FP64 accumulation/cast of their projection need only agree with
the real FP32 GPU output within the frozen tolerance.

**What a small cache changes.** Four independent empty-cache resets, ten
projection calls per history (prefill 8+8 rows, then eight decode rows).
On the first call the real O_DIRECT reader fetched the partial map and
retained four *already purchased* 217,088 B children (chunk IDs
1, 3, 7, 11; 868,352 B total). On the next nine calls it fetched the
other children and reused all four. Every one of the **40 calls** paid
31,350,784 B by 125 aligned preadv operations, including the catalog;
no preload, no carry across histories. The cold call used 60 children;
each later call used 64 (four RAM hits). Each history therefore read
313,507,840 B. 512 KiB source staging, transient decoded arrays and
Python overhead are separate from the 848 KiB retained payload.

At the 36 full-endpoint calls the largest absolute projection difference
from the actual GPU Q4_K output was 2.98e-7, versus up to 0.039685 on
the four cold calls. This demonstrates recovery of the **local weight
endpoint and projection on fixed inputs**, not recovery of already
perturbed hidden states, model scores or KV. It is direct file I/O
observed in the WSL guest, not hardware NAND counters. No timing claim.

**Subsequent gate (completed in the [live model](MISTRAL_ANCHOR_GRAPH.md)
and in [greedy generation](MISTRAL_ANCHOR_GENERATION.md)):** implement the cold-partial → warm-exact transition inside
this specific live Mistral projection, using the existing GPU input
and stream. Charge the cache against a real pre-existing RAM budget and
verify per-call reads/H2D. Compare with all-Q4_K and permanent-partial
controls on identical histories, including downstream full-vocabulary
scores and GPU-resident KV (no persistent KV diagnostics). Only then
consider held text, a second budget and end-to-end latency, followed by
other model families if Mistral qualifies.

Private WSL leaves `packet-anchor.iSJAp7` and `packet-attached.l9diXU`.
The [file digest list](evidence/mistral-packet-quality.sha256) is relative
to `elastic-host.6Bw2ZE`; weights, raw captures and packs stay on WSL.
In the anchor leaf, use the original WSL environment and pinned Python:

```sh
export PANEL="$(dirname "$PWD")/packet-attached.l9diXU"
export PKG="$(dirname "$PWD")/live-residual.KEYsoY" PYTHONPATH="$PANEL:$PYTHONPATH"
export CHILD_SHA256=ac1e28cd2550c2cc656e1da7e7e50afca970fbbae1b02d8d79170c9860b208c6
"$py" price_packet_anchor.py paid "$(cat catalog.pin)" | cmp - paid.json
OPENBLAS_NUM_THREADS=4 "$py" score_anchor_children.py score | cmp - held.json
OPENBLAS_NUM_THREADS=4 "$py" replay_anchor_warm.py verify | cmp - warm.json
```
