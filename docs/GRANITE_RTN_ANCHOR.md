# Granite: a progressive reference with an exact RTN8 endpoint

The [existing group128 on-demand stream](GRANITE_SELECTED_RESIDUAL.md)
benefited from refining whole experts, but missed the prespecified BF16
quality threshold even with all W8. This experiment separates the accuracy
of the endpoint from how aggressively a scheduler can skip refinements.
It does **not** reinterpret existing HQRA0001 bytes or change the default.

## Numerical control

Conventional signed symmetric round-to-nearest (RTN8), FP16 scale per
32 expert weights; every other weight remains BF16. Natural top-eight
routing, all 24 layers, GPU 0, deterministic mixture reduction. Same two
fixed training panels, separate paired four-window-block bootstrap per
panel (5,000 draws). Two independent processes per panel agreed exactly.

| 4,096-target development panel | BF16 PPL | RTN8 PPL | Upper 95% PPL difference |
| --- | ---: | ---: | ---: |
| A, seed 620415 | 20.7721 | 20.7628 | +0.409% |
| B, seed 620416 | 21.9652 | 22.0649 | +0.757% |

Both upper bounds are within 1%; this selects a **numerical destination**,
not a new held-out quality result or a speed claim. The independent Mac
replay matched both bounds. `progressive-1/rtn8-reference-v1/audit.json`,
SHA-256 `53217d1ddd6eadd4ab3641fd9702e88c6fcbee03e4eacae9a3a869add27a6855`.

## Proposed four-stage semantics

For each group use the same rounded FP16 scale as RTN8, `max(abs(w))/127`.
Encode the sign and highest magnitude bit in stage 1, and successively
lower pairs of magnitude bits in stages 2–4. An incomplete prefix
reconstructs at the midpoint of its remaining integer interval. The last
interval is one integer, so four stages reproduce RTN8 exactly, including
signed zeros. Each refinement adds the change between child and parent
midpoints; there is no independent execution of a residual. The scale
is carried by the base. The in-memory stripe is 128 rows, grouped by 32
within its 128-column tiles. Shape, stage ordinal, preceding digest and
body are checked before reconstruction. A missing suffix is executable
at the shorter prefix; a gap, swapped parent or corrupted body is rejected.

`harpq.granite_rtn_anchor` produces experimental **in-memory bodies
only**; stage hashes have a distinct domain. There is no new production
pack, manifest version, O_DIRECT implementation, GPU weight-memory saving
or performance measurement for this encoding yet. In particular the
old codec's W4/W6, byte bill, and clock do not transfer to this candidate.
Incomplete midpoint prefixes can be inaccurate around zero. A competitive
endpoint does not guarantee competitive W4/W6 or selective-W8 quality.

## Endpoint verification on the complete Granite model

`scripts/granite_rtn_anchor_witness.py` encoded and decoded all 12,288
stripes of all 1,536 expert matrices (1,207,959,552 scalar weights).
Decoded W8 float bit patterns matched the independent ordinary RTN8
implementation for every weight before BF16 placement. On both matrices of
layer 0/expert 0 and layer 23/expert 31, all four prefix reconstructions
and all 16 GPU dot-product checks matched independent numeric oracles.
Other matrices were exhaustively compared at W8, not at all four depths.
Raw body totals before framing: 360 MiB at the base and 288 MiB per suffix
stage for the whole expert bank (not bytes per generated token).

The complete rerun matched all loss values, predictions and sorted router
sets over both panels, 8,192 targets. Mac verified that both output archives
were byte-identical to their ordinary RTN8 counterparts. WSL archive:
`progressive-1/rtn-anchor-v1/result.json`,
`ba2661a607e9011d462af1ae6ba8b14cb99bed35cc27a6646f234dab37f3cce0`.

Next: before new held-out data or format promotion, measure the W4/W6
prefixes and the predeclared two-of-eight whole-expert W8 policy of this
**new** code on development data, including calibrated same-byte static
and same-group RTN controls. Qualify an explicitly versioned, aligned
reader/writer and repeat real packet parity before transferring runtime
or performance claims. No standardized benchmark or cross-hardware win yet.

Follow-up: the [separate on-disk qualification and mixed-prefix screen](GRANITE_RTN_MIXED.md)
are now complete; the numerical endpoint above is unchanged.
