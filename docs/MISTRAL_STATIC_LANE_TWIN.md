# Can the fixed policy be replicated by a static mixed Mistral?

Frozen comparator, not a performance result. The 210 MiB HARP candidate
retains terminals on even layers for the entire request. It does not
change quality with the token. On this schedule a static model can choose
*the identical gate and up matrices*. This control matters even if HARP
beats uniform Q4 in storage traffic or latency.

- On each of 16 even layers choose the existing native Q4_K group; on
  each of 16 odd layers choose the existing learned parent/middle pair.
  Do not learn a new selector, quantize again, or use held-out text.
- There are 224 groups of each kind. Compact packed payload:
  `224 × (4,718,592 + 3,735,552) = 1,893,728,256 B` (1,806 MiB).
  Keep the first 34 even and first 16 odd groups by layer/group index;
  `34 × 4,718,592 + 16 × 3,735,552 = 220,200,960 B` (210 MiB).
  This exact whole-group quota uses no timing or token history.
- With one contiguous read per uncached group, this construction predicts
  398 calls and 1,596 MiB per full pass, versus 448 calls and the same
  bytes for paired HARP. The compact bank, cache fill and serving graph
  must actually be built and timed to turn that prediction into evidence.
- Offline witness: `scripts/witness_static_lane_twin.py` compares 64
  projected matrix digests from the already sealed, independent native
  decoder and learned-middle oracle against the real resident graph.
  This tests identities and accounting, **not execution of the static twin**.

Verified on WSL from the sealed real banks: all 64 gate/up digests
matched. The 34/16 whole-group quota retains exactly 220,200,960 B,
leaving 1,673,527,296 B across 398 groups. The measured four-arm clock
did **not** include this fifth method. Original witness SHA-256
`03bdf921c449dff1af952bc6ad9578348afc6667df5fc31a76a17c8e2a4ee728`.

Next GPU protocol: construct the flat static bank losslessly; independently
authenticate the original stripe-level payloads (including both logical
packets on odd layers), not just an outer group hash. No reads from the
discarded representations during runtime. Charge cache fill and all actual
direct reads; require exact GPU matrix hashes, all 227 common tensors and
full-vocabulary logit identities vs paired HARP at every compared step.
Use the same GPU-0-only single-pass kernel, capacities, no-swap scopes
and A histories as the [four-arm clock](MISTRAL_PAIRED_EXTENT_CLOCK.md).
Repeat in both orders in fresh processes; apply the same median, p95,
ready-TTFT and prompt-win criteria without weakening them.

Then test a varying budget or demand *only if defined prospectively*. At
fixed quality, cache and histories, a static twin winning is evidence
against attributing a latency benefit to the progressive format. It does
not test the separate ability to change precision without another model.
