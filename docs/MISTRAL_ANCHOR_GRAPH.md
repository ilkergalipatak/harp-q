# Live cold-to-warm Mistral anchor: registered functional experiment

Use the existing [cold-start manifest and maps](MISTRAL_PACKET_ANCHOR.md)
without fitting or downloading anything. Only replace layer 16's FFN down
projection. WSL2 RTX 4090 GPU 0, FP32 / TF32 off, batch one, archived
development histories 0–3, original 16-token prefill and eight teacher-forced
decode steps. Four distinct fresh workers per history: stock Q4_K, framed
always-full, framed permanent-partial, and framed cold-partial → warm-full.
The framed paths split the prefill into 8+8; count two real reads and two
actual GPU GEMMs. The stock graph remains unsplit. Distinguish numerical
splitting effects from approximate weights; do not compare clocks.

All framed arms reassign the old 33,030,144 B host slot for the target to
the same four 217,088 B low-plane extents (848 KiB), filled on ordinary
first purchase, with no preload. Account for host reads, cache hits, H2D
and temporary buffers separately. Direct-read the authenticated catalog on
**every** projection call and enforce 30 MiB there (45 MiB solely for the
cold always-full control). No extra model-sized allocations; reconstruct
native packed blocks in the existing common-bank scratch on the host,
expand into the existing GPU weight scratch, and pass actual on-device
activations and the model's stream/BLAS handle. For a missing child, the
GPU decodes the true midpoint, not a fabricated fully paid low plane.

Verify stock vs its full archived score/KV digests; verify framed full
against stock (local rtol=atol=2e-4, scores and KV rtol=atol=.002, all
greedy IDs). Validate at every step identical target input and downstream
pointer continuity; warm must recover the local full projection after
its first call (2e-4). Numeric comparison of KV uses a separate swap-free
RAM-only observer, never persisted KV. Report every position's full score
vector error, greedy agreement and KV drift vs stock, including first eight
positions and newest slot separately. Primary directional comparison:
warm vs permanent partial on the 8 decode steps, per-history score RMS,
newest-slot KV RMS, and aggregate greedy agreement. A directional win
requires both RMS metrics lower in every history and no lost aggregate
greedy agreement. A 0.002 non-equivalence is reported even if warm wins.
Resource ceilings unchanged: model host high/max 1472/1536 MiB, swap off,
board ≤2560 MiB. Any high event vetoes timing. This is one hybrid matrix
on reused dev histories, not a language-quality or external speed result.

## Result on Windows / WSL2, physical RTX 4090 GPU 0

All 16 model processes and four no-swap observers completed. The stock
archive reproduced; the full framed control passed (maximum absolute
logit / KV differences 8.35e-6 / 7.99e-6). Warm matched stock's **local
GPU projection bit for bit on all 32 decode steps**. That did not erase
the KV written from the cold half of the prompt:

| Fixed-input decode, four histories | Permanent partial | Cold → warm |
|---|---:|---:|
| Pooled full-logit RMS vs stock | 0.017133 | 0.002904 |
| Pooled newest-slot KV RMS vs stock | 0.006896 | 0.000708 |
| Greedy agreement | 32/32 | 32/32 |
| Histories passing the complete KV tolerance | 0/4 | 0/4 |

Both RMS measures improved in each history; the per-position logit RMS
did not fall monotonically. Each warm history incurred 313,507,840 B
target reads (10 × 31,350,784 B), vs 305,692,672 B permanent partial
and 314,376,192 B always full at equal retention. Saving vs the latter:
868,352 B per history; all three transferred the same 330,301,440 B
of target weights to GPU. Stock uses a different, larger target RAM
slot; its traffic is not the framed denominator. The board peaked at
2538 MiB, but host memory.high events vetoed timing.

Private evidence: the first worker in `anchor-graph.MRhYRF` rejected a
new pack path before the first target read. Kept the failure; allowlisted
only the two pinned input pack paths and started fresh. Replay in
`anchor-allowed.LJ5OII`: `"$py" audit_anchor_graph.py | cmp - report.json`
in its original environment. [Artifact digests](evidence/mistral-anchor-graph.sha256).
The [free-generation follow-up](MISTRAL_ANCHOR_GENERATION.md) tests an
observable consequence of this residual error.
