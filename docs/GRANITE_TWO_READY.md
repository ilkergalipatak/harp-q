# Can two ready Granite-MoE requests actually share expert packets?

Offline screening while the dense Mistral qualification runs; no new
prompts, model, GPU workload or speed claim. Use the certified, pinned
Granite clock qualification: the original sixteen independent requests,
two waves, first registered order. Pair adjacent scored requests within
each wave, never warm-ups, never optimize partners by route. Compare the
16 already-emitted continuation positions at equal step, same layer only.
Count overlap in top-eight and top-two experts. For a shared expert,
count its W6 file base only when both single-request traces read it,
and its W8 refinement only when both requested top-two precision.
For H2D count base when both transferred it. Reconcile each original
bill, each rank and trace SHA before reporting.

This computes potential duplicate traffic removed by sharing identical
stage payloads, **holding original prior residency fixed**. It does not
simulate a new warm-cache state, grant free GPU memory, or permit loading
an unselected expert. A real two-request MoE test is worth prioritizing
for traffic if this accounts for at least 10% of original expert file
and H2D bytes at both budgets. No extrapolation to all model bytes.

## Result: there is a measurable overlap to test physically

Eight adjacent pairs × 16 decode positions × 24 layers = 3,072
pair/position/layer observations. The two lanes selected **8,225 common
experts** (2.68 of eight per layer on average), including 943 occurrences
where both requested the W8 refinement (0.307 of two). The two budget
views have the same routes; do not double the sample. A matching expert
is not synonymous with a matching disk read.

| Host/tracked GPU MiB | Original file B | Overlapping file B | Fraction | Original H2D B | Overlapping H2D B | Fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 224/288 | 63,544,590,336 | 8,172,568,576 | 12.86% | 62,619,549,696 | 9,119,662,080 | 14.56% |
| 384/320 | 53,626,699,776 | 6,293,979,136 | 11.74% | 58,551,828,480 | 7,928,610,816 | 13.54% |

Both pass the prospective feasibility threshold. The denominator is
expert traffic only. No two-request Granite inference has been timed or
run in this study. Next: an authenticated, on-demand W6 base shared only
when both active routes demand it; W8 suffix only for its requesting
lane(s). Preserve each lane's mathematical precision and separate KV,
including when the same expert ranks top-two in one request only.
Check full logits, routes, emitted IDs and actual I/O against two serial
generations before any clock.

Recreate with `PYTHONPATH=src:scripts python scripts/screen_granite_two_ready.py
PATH/TO/context32-v1/cert-clock-v1`. Preregistration `f62db0c`, evaluator
`95df8fd`; [previous artifact pins](evidence/granite-cert-clock.sha256).
Mac/WSL result SHA-256: `989d79e0b92c53473b46a3926c2ce00634b8310c27eff7c18e3b9be4bedbc4ca`.

### First physical boundary gate (before the run)

Use the [existing independent Granite operator capture](GRANITE_NATIVE.md),
not the 16-request screening panel. Pair the two distinct seven-token
histories at equal positions: 168 pairs of trained layer inputs. Recompute
both routers from the inputs; a worker must not see expected routes or
outputs. Use a cold per-layer expert union (no persistent expert cache).
For each selected expert direct-read and authenticate the larger requested
prefix once; GPU projections must each use **their own** requested depth.
Release/reuse the current expert scratch, never build dense unions.
Require the complete native operator record from each lane (including all
selected intermediate vectors, router order, gates and mix) bit-for-bit
against its original independent native output. Verify file reads, requested
identities and weight-copy payloads against per-expert geometry, including
at least one mixed-depth case. No new latency or full-generation claim.

### Native boundary result: only the selected union was read

WSL2/ext4, RTX 4090 GPU 0, driver 610.88, CUDA 12.9 / GCC 12 / SM89.
The C++/CUDA operator loaded one expert's authenticated paired input/output
prefix, reused its compact GPU buffer, and ran each lane at the requested
depth. All **336** independent records matched bit-for-bit: router scores,
ordered IDs, gates, up, activation, down and final expert mixture. Across
168 layer pairs there were 698 shared occurrences, 164 at different
depths. The 1,990 actual direct reads were precisely the selected union;
no unselected expert was read. The union read 3,188,064,256 file bytes
and copied 2,760,572,928 expert bytes H2D. Independent cold requests for
the same routes require 4,271,898,624 / 3,699,376,128 bytes: **25.37% /
25.38% less**. The Linux process file counter agreed exactly.

Scope: 384 MiB host, no swap; 140,746,752 B peak. Native tracked GPU
model allocation 4,874,432 B under a 320 MiB ceiling, not total VRAM.
No prior expert residency and no end-to-end timing. Do not transfer this
25% to the separate cache-aware 16-prompt trace screen above. No model
download. Next: integrate the selected union into the actual two-request
full Granite decoder with private live KV, prefix cache budgets and real
stops; qualify full-vocabulary scores and routes before timing.

Reproduce the private compiler and runtime mounts with
`bash scripts/run_granite_ready_boundary.sh build|run ROOT SRC NATIVE_STUDY FRESH_STUDY`
(invoke build and run separately, run only after GPU 0 idle/lock check).
Audit with `PYTHONPATH=src:scripts python scripts/audit_granite_ready_boundary.py
NATIVE_STUDY FRESH_STUDY PERIOD_SHA IDLE_SHA`. Source `985369f`; Mac
reproduced the WSL report byte-for-byte. [Checksums](evidence/granite-ready-boundary.sha256).
