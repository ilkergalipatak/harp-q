# Does a subset of down layers already beat the full path?

Exploratory post-profile diagnostic, fixed before inspecting any layer
winners. From the two sealed [QF/FQ profile pairs](MISTRAL_PROJECTION_CLOCK.md)
use six measured positions per arm. By layer take the mean enclosing
down-projection host-call time (no CUDA fence). Match each Q base tier to
F at **every** position. Charge Q for its lower prefix plus all its
selected down reads and uploads; F for its complete down prefix. Require
non-increased file and H2D bytes at each position, strictly lower mean
host-call time on QF and a repeat on FQ. Report 32/32, including failures.
This screens candidates for a new hybrid experiment; it is not the time
of an unexecuted hybrid. Changing the prefix plan can change cache slots,
I/O overlap and downstream activations.

## Result

All 32 layers had comparable source tiers and no higher file/H2D bill
at any measured position in either pair. In each layer Q saved
7,458,816 guest-file bytes and 7,335,936 H2D bytes per decode position.
Nevertheless, every layer's mean enclosing call was **slower**:
+10.87 to +16.81 ms in QF and +11.05 to +17.64 ms in FQ. Thus **0/32**
discovery candidates and **0/32** replicated candidates. This does not
rule out hybrid placement under a different cap or a different reader.
It does rule out selecting any layer on evidence that this implementation
already dominated F on this history. Do not manufacture an additive
end-to-end speed forecast from these host intervals.

Reproduce with `scripts/screen_projection_layers.py PROJECTION_CLOCK_ROOT`.
Portable result SHA-256
`b54045d56786ebd2dd582a2b783096fc8bf97dc7ce362050420c8860bb74bfcd`.
