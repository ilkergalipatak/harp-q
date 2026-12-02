# Does a delayed expert refinement leave a KV trace in a full MoE?

The [Mistral result](MISTRAL_LIVE_DECODE_INTEGRITY.md) motivates the
question, not its answer. Granite has a 24-block MoE: each router
selects eight experts, with only the first two normally receiving W8
instead of W6. Keep those two concepts separate: never remove an
expert required by the router; defer only its optional precision.

## What the existing physical traces already establish

Replayed all four earlier native [self-fed extent workers](GRANITE_SELF_FEED.md).
Verified their pinned histories, routes, actual precision, prior cache
tier and every expert file/H2D receipt against the original HQRG frame
geometry (491,520 projection calls including warm-ups). Two waves of
eight measured prompts plus two excluded warm-ups per wave, the same
16 prompts at both budgets. Replay is CPU-only; **no new Granite
faulted model forward or GPU clock** in this study.

| Expert weights only, two consecutive decode positions 17–18 | Guest-file bytes | H2D bytes |
|---|---:|---:|
| Actual intact totals across all blocks, tight cap, range over 16 prompts | 462,815,232–527,695,872 | 481,198,080–499,089,408 |
| Actual intact totals, wide cap | 362,545,152–473,137,152 | 440,303,616–477,364,224 |
| Local traffic avoided by withholding W8 at one block, fixed calls | 1,835,008 | 1,572,864 |
| Optimistic floor on replaying two full healthy forwards, even if every W6 prefix were free | 44,040,192 | 37,748,736 |

The last two rows are **geometry, not measured counterfactual traffic**.
The original implementation retains at most W6 at either tier, never the
optional W8 suffix. The local charge is two tokens × two refined experts
× the combined W8-minus-W6 bytes of their two projections. A full
replay pays at least that suffix bill in each of 24 layers regardless
of which experts are chosen. Thus even ideal base caching cannot make a
full replay traffic-positive **solely to recoup the local saving** from
one gap. A changed early router could change other bills; this is not a
bound on end-to-end savings of every possible controller. It is not a
latency estimate, a physical NAND counter, or a claim about other layouts.

## Next physical test, before opening additional data

On WSL GPU 0 use the existing native 32-position model, wide cap first,
prompt-only greedy inputs, unchanged extent placement, GPU KV. Freeze
the first two measured prompts of the existing native self-fed panel;
run intact, block 0 gap and block 23 gap. In the gap arm, suppress the
final W6→W8 stage only for the two experts actually ranked first/second
at positions 17 and 18. Restore normal refinement at 19 and continue to
31. The loader must not read or upload those suffix bytes; check applied
depth and all eight selected IDs, both projections and actual native
file/H2D bytes. Preserve the usual fail-closed rule for corrupt selected
payloads. This is scheduled deferral, not a missing-file integrity test.

Require the intact rerun to reproduce its own sealed native score and
route bytes. Compare each arm's scores, router sets, rank order and
first different greedy ID starting from the same prefix. Distinguish
same-history KV effects from differences after a token branch; replay the
actually consumed IDs in a separate matched-input control if needed.
Do not assume the terminal layer will leave future **text** unchanged.
No timing promotion, WMT panel, held-out Granite data, or new download.

Replay: `PYTHONPATH=src:scripts python scripts/screen_granite_repair_floor.py
SELF_FEED_ROOT docs/evidence/granite-self-feed.sha256`.
Mac/WSL report SHA-256 `d907bd0276980c4f72e6fd5fdbfa8b2965ffe833c4d41b69171bf234a17a551a`;
source archive `2374e9384e259faa5c6ec56f47d45937598c977470a2081bfa1d53903d3e4dd8`.
