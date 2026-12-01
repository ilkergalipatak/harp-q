# MBL1: what must be read when several input positions are ready?

Frozen before counting joint masks. The decode operator asks for 112
of 224 bands for one down projection. A prompt can present several
different activations at the same layer. Share the *read* of their
union, never apply that union as the precision mask for every row.
This is about co-ready inputs, not predicting future generated tokens.

Use the existing two 12-position predecessor captures, layers 0/W6
and 1/W8, both dynamic and opposite-source-fixed policies. Keep each
source separate, in original order. Group adjacent rows in nonoverlapping
widths 2, 4 and 12. Compare against both (a) the pinned width-one
request bills and wire digests, and (b) one complete final stage per
group, not one per position. Charge all maps, catalogs and bodies.
Report separately direct guest file bytes and the size of a proposed
device wire; CPU experiments do not measure H2D or CUDA speed. Model
union coverage of all 32 archived layers separately from physical reads.

On WSL ext4 require one verified catalog per nonempty group, zero gap
reads, exact native depth-64 SQEs/CQEs, one unique body per union band,
and an independent width-one wire identity for **every** row at every
width. Test an absent optional file for each layer/source: an empty
wire for all positions, no data request. Reject corrupt data; never
silently drop part of a requested union. Do not expose the original
upper-stage files or full weights to this worker. No GPU admission, new
pack or full-model quality decision from this study.

### Result on existing weights, WSL2 ext4

All 80 nonempty groups and four missing-file controls passed on the
CPU-only reader (Linux 6.6.87.2, 1 GiB/no swap, peak 105,365,504 B).
All 288 nonempty row fingerprints agreed with the prior independent
width-one reader; the 48 positions in absent groups had no leaf body
and no data submission. There was no read through a gap. The wire
contains one 4-KiB signed band-slot table per position followed by a
single copy of each requested body. These are compute inputs checked
byte-for-byte by SHA-256, **not** measured device copies or GPU outputs.

| Dynamic width | Groups across 48 layer/position cases | Mean bands/group | Measured file bytes | Less than separate calls | Less than one full MBL1 per group |
|---:|---:|---:|---:|---:|---:|
| 2 | 24 | 160.38/224 | 252,542,976 | 28.44% | 28.38% |
| 4 | 12 | 201.75/224 | 158,810,112 | 55.00% | 9.93% |
| 12 | 4 | 223.75/224 | 58,703,872 | 83.37% | 0.11% |

The last column charges the same directory and all 224 raw band bodies
once per group. Against one **original framed** final stage per group,
the corresponding byte reductions are 28.96%, 10.65% and 0.91%. At
width 12 the proposed dynamic wire is 58,851,328 B; four full raw
final-stage bodies alone are 58,720,256 B (the raw bodies do not encode
row selection). There is no evidence for a 50% prefill H2D saving.
The fixed policy's masks are identical within each source/layer: its
union stayed at 112 bands for every width and used 29,409,280 file
bytes at width 12; this does not make it a quality-equivalent policy.

In the separate 32-layer calculation for width 12, 7,135/7,168
band IDs (99.54%) were needed on WikiText and 7,119/7,168 (99.32%) on
Shakespeare. These are **modeled** from older 12-position activations,
not measured traffic on the current 16-token MC1 prefill. Single live
decode positions still require only their own 112 bands. Future model
evaluation must price prefill and decode separately.

The existing single-worker staging tree is the source base. Use
`bash scripts/run_mc1_prefill_union_wsl.sh SCREEN_ROOT WSL_ROOT MC1_PACK CRC PYTHON`
with the [pinned](evidence/mistral-mc1-down-bands.sha256) worker archive
in `down-band-screen-v1/prefill-union-v1`; set `HARPQ_UNION_SHA` to its
hash. Replay with `scripts/audit_mc1_prefill_union.py audit RAW SHA
SCREEN_RAW SINGLE_RAW`. The new worker could not see SINGLE_RAW or the
original framed weights. The Mac reproduced the WSL report SHA-256;
no weights, activations or logits were transferred.
