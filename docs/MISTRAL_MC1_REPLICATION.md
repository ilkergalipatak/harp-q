# MC1: prospective two-prompt replication and transfer floor

Freeze before scoring: use zero-based row **256** (the midpoint) of each
existing 512-row WikiText and Shakespeare panel. Expose its first 16 IDs
only. Require both prompts to differ from each other and both MC1 row-zero
prompts. If not, stop; do not redraw. No new corpus, download, scale, budget,
or routing rule. These are new MC1 *generation* cases, not unseen quality
data. Keep the [failed row-zero primary](MISTRAL_DOWN_CELLS.md) unchanged.

Run the same six isolated GPU-0 scopes: two independent dense full-history
controls, then four physical 2/4-GiB no-swap workers. Four greedy emissions
or EOS. In each control, save both the final-history and the first-issued
logits/ordered pages in that same process. For **each reference separately**,
require identical emitted tokens and stop, max absolute logit error ≤0.003,
max row-relative L2 ≤0.0001, zero greedy, selected-set and ordered-rank
disagreements; never compare past a divergent input. Require bit-exact
physical outputs between caps, the original per-forward down depths,
per-position queue and byte receipts. Report both judgments; overall pass
only when both pass for both prompts and caps. No timing admission from
this pilot alone.

Transfer accounting independent of ranks: each ordinary decode step uses
the cold packed projection payload once per distinct tensor, plus the
actually selected up-pages and one embedding row. With an unchanged GPU
weight-slot budget, even ideal arbitrary packet placement cannot save more
H2D bytes than that budget per step (same bytes/codec, no recomputation,
no retained weights outside slots). Compare actual H2D to this optimistic
floor; identify the greatest possible placement-only saving. Do not
interpret it as a bound for new encodings, new bits, batches, alternate
compute placement, or physically different budgets.

### WSL2 GPU 0 result: first-issued pass; joint qualification failed

All six isolated Mistral-7B-v0.1 workers completed the four emissions,
batch one, without swap. At both host caps WikiText emitted
`28723,13,13,1064`; Shakespeare emitted `315,511,28725,304`.
All 19 FP32 score rows and page choices were bit-identical between caps
within each source. Reference comparisons are tolerance-based:

| Source | Reference | Max abs logit error | Max row-relative L2 | Changed greedy / sets / ordered decisions (of 608 layer-positions for choices) |
|---|---|---:|---:|---:|
| WikiText | First-issued | 3.77e−5 | 2.50e−6 | 0 / 0 / 0 |
| WikiText | Final history | 8.15e−5 | 5.06e−6 | 0 / 0 / 1 |
| Shakespeare | First-issued | 1.34e−4 | 1.03e−5 | 0 / 0 / 0 |
| Shakespeare | Final history | 1.64e−4 | 1.24e−5 | 0 / 0 / 0 |

The dense oracle itself exchanged bands 179 and 176 at ranks 26/27
when recomputing WikiText position 13, layer 24 (zero-based). The
physical ranking matched the first-issued order. No file selection
changed. This reproduces the *kind* of the earlier row-zero difference,
not its location. Neither failed joint gate is a latency admission.

All 12 warm decode observations (3 × 2 sources × 2 caps) had the same
4,860,157,952 unique payload bytes and 1,056,964,608-byte GPU weight
budget. The optimistic H2D floor is 3,803,193,344 bytes; measured
3,803,717,632, only 524,288 bytes (0.0138%) above it. Retained bytes
reconcile exactly to the 1,056,440,320-byte occupied pool. WSL guest
file reads were 3,475,251,200 / 1,697,128,448 bytes per decode step at
2/4 GiB host caps. These are neither physical NAND counters nor a hard
cap on total VRAM. Reordering these same unmodified packets at this
budget is not a material dense single-request H2D optimization.

Use `scripts/launch_qcompact.py down-free4 … --mc1-midpoint` with the
two original quality panels. Replay with `scripts/audit_free_generation.py
STUDY RECEIPTS_SHA CONFIRMATION ANCHOR_MANIFEST --mc1-down --mc1-midpoint`.
WSL and Mac produced byte-identical summaries; see the
[artifact pins](evidence/mistral-mc1-replication.sha256).

### Separate feasibility screen, registered before reading compressed sizes

Change only candidate **transfer representation**, not the quantizer.
Use all 32 genuine down matrices at the measured depth (28 W6, 4 W8).
For each compact stage independently, split into contiguous 64-KiB
blocks; compare raw bytes with zlib level 1 (no dictionary), send the
shorter body and charge a 4-byte mode/length header per block. Decode
every record back to the original bytes. Reconstruct actual resident
sets with the existing placement algorithm and authenticate both caps'
observed warm projected bytes. Only down bytes that would cross H2D
count; other payloads are unchanged. Advance this codec toward GPU
implementation only if its modeled savings are at least **5% of total
warm H2D at both caps**. This is an engineering screen, not an entropy
bound, new serving format, measured H2D, latency or quality result.

**Result: stop the down-only codec.** WSL opened the authenticated MC1
pack with O_DIRECT. All 100 active stages, 22,848 blocks, round-tripped
exactly (8,064 blocks selected raw; zlib 1.3.1). Replaying the original
224 projection sizes and the allocator at both caps showed that all 32
down matrices cross H2D each warm step. Compression including headers
would change down bytes from 1,497,366,528 to 1,406,726,257 (−6.05%),
but total H2D from 3,803,717,632 to only 3,713,077,361 (**−2.383%**).
This is a modeled byte reduction, not a measurement on a GPU codec.
It failed the 5% gate; do not implement or time that down-only decoder.

| Active stage across down matrices | Matrices | Original compact bytes | Screened wire bytes |
|---|---:|---:|---:|
| Base | 32 | 499,122,176 | 416,392,872 |
| Second | 32 | 469,762,048 | 461,818,825 |
| Third | 32 | 469,762,048 | 469,790,720 |
| Fourth | 4 | 58,720,256 | 58,723,840 |

The base alone accounted for 82,729,304 of the 90,640,271 saved bytes.
This motivates a *different*, as yet untested wire: compress only base
stages across streamed projection families, keep other stages byte-for-byte
in their current wire. Reconstruct actual residency and charge headers
before considering GPU work. Do not infer other families' compressibility
from this table.

`scripts/screen_down_transport.py measure PACK CRC_LIB` verifies and
measures on WSL. The `replay STAGES_JSON STAGES_SHA MIDPOINT_STUDY
ANCHOR_MANIFEST GROUP_JSON MC1_MANIFEST` subcommand needs only receipts
and metadata; it gave byte-identical reports on Mac and WSL. The [pins
file](evidence/mistral-mc1-replication.sha256) lists both archives.
