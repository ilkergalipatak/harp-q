# Directly addressable stage zero: MB1

Freeze before examining mask frequencies. The [zlib wire](MISTRAL_BASE_TRANSPORT.md)
saved bytes but lost the operator clock. MB1 is an experimental **host-to-device
layout** after packet authentication, not a new quantizer or SSD container.
Keep the four stage semantics, all scales, residuals, selected pages and slot
assignments unchanged. No new model, corpus or device.

Encode one matrix at a time. Mode is a four-byte little-endian word: 0 plus
the old base or 1 plus the masked base; prefer raw on a tie. Masked mode keeps
all FP16 scale bytes in stripe order followed by dense sign octets. Divide the
upper magnitude plane into 1,024-weight supergroups, each with four groups
of 32 octets. Each 40-byte descriptor contains a u32 absolute payload offset
(relative to the payload start), four u8 group offsets and four pairs of u32
tag bitplanes. An octet with population 0, 1, 2, or more has tag 0, 1, 2, or
3 and pays respectively 0, 3 (index), 5 (combinatorial pair rank), or 8
(literal) bits. Pack little-endian per group, round each group to bytes,
include one final zero lookahead byte and round the wire to 4 bytes. Two
population counts determine an octet's bit offset, with no history scan.

Read all 224 real stage-zero packets (original, grouped up, MC1 down) from
WSL. Require byte-exact round-trip including scales and all 224 original
compact SHA-256s. Replay both sources and both host caps of the frozen
midpoint run. Charge the entire wire only where the original projection
crossed H2D. **Advance at ≥5% of total warm-step bytes at both caps**; if
not, stop MB1 without a kernel timing or layout search on these weights.
If it passes, use the seven previously fixed nonresident family representatives
and all four prefixes for a fused, no-materialization GPU correctness check.
An operator speed claim additionally needs a fresh matched H2D + projection
clock at the actually active depths, not an isolated copy or a CPU time.
