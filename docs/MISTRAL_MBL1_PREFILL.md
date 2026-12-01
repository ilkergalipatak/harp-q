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
