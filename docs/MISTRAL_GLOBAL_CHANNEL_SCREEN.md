# Global channel purchases at the protected-lane price

**Protocol before reading the candidate's held results.** Compare one new
placement to the frozen HQLAN001 learned selector, not only to the weaker
fixed or static-three-bit controls. Keep the same 256 protected input
channels per layer, shared by gate/up; keep every row, native scale, and
residual digit convention. The only change is where those bits are spent.

For column c in group g, rank by the product of its first 1,024 teacher
positions' summed squared activation and the summed squared native Q4_K
affine steps for g over all rows of both roles. Unprotected scalar error
is ±½ step. This diagonal proxy is therefore fit-only and ignores input
correlation; test actual signed output error rather than reporting the
proxy as quality. Break ties by lower channel ID, select globally, then
sort the 256 selected IDs for wire order. Use an exact colex subset rank
in 173 little-endian bytes per layer (5,536 B total). Budget remains
8,192 B for the catalog including all existing metadata and centers.

Freeze all selectors before scoring the second 1,024 teacher positions.
Same 32 layers, both roles, fully materialized matrix projections against
native Q4, deterministic FP32 GPU 0, TF32 off, 4 GiB/no-swap CPU scope.
First reproduce the incumbent SSEs and independently check direct weight
projections. Require ≥5% pooled squared-output-error reduction vs the
learned incumbent **in each role** and strict wins in ≥24/32 layers in
each role. No choosing a different selector after inspecting this proxy.
No language panel or latency claim from this gate. Only a pass permits a
new authenticated bank and a calibration-A language comparison at the
previous +1% margin, also requiring improvement over the frozen incumbent.

## Outcome

The sealed 5,536-byte selector retained 184.875/256 incumbent channels
per layer on average. Mean captured fit energy rose from 21.929% to
22.853%; on average 20.25 native groups/layer received no exact lane.
The original static and learned SSE arrays reproduced bit-for-bit.
On held activations all 32 layers improved in both roles, but the pooled
reductions were only **1.4850% gate / 1.4542% up**. All 192 direct checks
passed (worst relative norm discrepancy 4.22e−6). **Missed 5%: stop.**
No global-layout bank, language panel, or timing run. The incumbent
remains the two-per-group learned layout. This is projection error
relative to native Q4, not perplexity or generation quality.

WSL2/ext4, RTX 4090 GPU 0, driver 610.88; same deterministic FP32
settings and pinned inputs as [the incumbent](MISTRAL_PROTECTED_LANES.md).
Run `scripts/screen_global_channels.py fit` then `screen` in a fresh
study cwd using the incumbent's G/A variables and LS pointing to its
study directory. Original private receipts: `lane-screen.LByGKP/global-fit.XLlXgE`.
[Receipt identities](evidence/mistral-global-channels.sha256).
