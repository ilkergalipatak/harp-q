# Mistral: a physically resident calibrated control

## Prospective protocol

Use only the previous physical slice's eight distinct 64-position histories;
no redraw, external expansion, new weights or outcome-driven row exclusion.
The dynamic comparator is the sealed quality-slice-v1 result
`ef10856fe2f2d40ce0847f67766767ac80244c2cca30ec0b4461ac0096686146`.
This is a mechanism/quality study, **not** online decode timing.

On WSL RTX 4090 GPU 0 run fixed calibration bands in the same packed
32-layer, 16+48 teacher replay. Give the 924 calibrated pages votes
924 through 1; sum per eight adjacent physical pages. Take the 59
highest bands, ascending physical ID on ties. Do not consult the test
activation or target to select optional pages. Mandatory reads, KV and
arithmetic remain unchanged. At 4 GiB run all eight fixed controls with
a fresh read for every request. Then at 2 and 4 GiB run all eight using
the existing one-bundle compressed GPU scratch; no optional RAM store,
no additional GPU pool. A cold miss must read and verify 472 pages
against the current parent and enqueue the copy before publishing a hit.

Check every chosen page against the original authenticated calibration.
Require identical logits (bits) and page order between physical reload
and retain at both caps and absolute row NLL difference at most 0.0001
from the archived dense fixed policy. Compare with the **actual** dynamic
scores and traffic per history and source: arithmetic mean paired NLL,
relative PPL and window wins. Count adjacent identical dynamic page sets
within a layer before interpreting the one-slot comparison. A partial
overlap is not a hit. Check each actual queue receipt and byte count:
reload 8,872,001,536 file / 8,758,231,040 H2D bytes per history; retain
4,974,444,544 / 4,860,674,048 with exactly 32 cold loads and 2,016 hits.
24 scopes, 150,567,124,992 total expected file bytes. Report failures;
no general model-quality, SSD media-counter, total-VRAM or speed claim.
