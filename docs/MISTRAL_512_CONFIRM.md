# Locked Mistral-7B-v0.1 WikiText-test confirmation

Fixed before selection or scoring. No fit, new downloads or hardware change.
The candidate is the previously frozen 8-page policy (59 bands of 32 KiB
in each of 32 up projections). The down, gate, attention, map and budget
remain those of the 32-KiB pilot. Confirm **language quality**, not timing.

Use the hashed official raw WikiText-2 test stream, same tokenizer and
65-ID independent contexts (64 targets). Select 16 windows from each of 32
equal positional strata, deterministic random order within each, seed 620403.
Sort the final starts; leave at least 64 unused tokens between windows and
historical test intervals. Reject any exact 12-token span shared with a
blocked interval, recorded earlier panel, development window or another
chosen window. If any quota fails, stop before scoring; no substitution
from another split or seed. Emit and hash all 512 rows before running the GPU.

Four locked arms: micro, previous dynamic472, matched staticmicro and
llama.cpp Q4_K_M. Teacher forcing, 32,768 targets/arm, no cross-window KV.
Eight fixed chunks of 64 for HARP-Q, 16 pieces of 32 for llama.cpp. Evaluate
the entire panel without optional stopping. Per-window mean next-token NLL;
PPL is exp(mean NLL), not mean PPL. Paired percentile bootstrap (10,000
draws, seed 620300), neighboring sorted window pairs as blocks. Candidate
upper one-sided 95% log-PPL ratio must be <= log(1.01) vs Q4_K_M and
<= log(1.005) vs dynamic472; beat staticmicro in mean, also report its
upper bound. Repeat bounds with 32 positional strata resampled as whole
blocks to expose source clustering. A win not robust to the coarser check
is reported as sensitive, not as a family-wide promotion. HARP-Q stays
a prototype regardless of this one language screen.

## Result (2026-11-30)

The gate passed under both block sizes, on a single RTX 4090 (WSL2, GPU 0).
This confirms the prespecified noninferiority margin, **not superiority** over
llama.cpp. All four arms scored the same 32,768 next-token targets.

| Arm | PPL (lower is better) | Candidate vs arm | Upper 95%, neighboring pairs / whole strata |
| --- | ---: | ---: | ---: |
| HARP-Q eight-page demand (candidate) | 18.54095 | — | — |
| llama.cpp Q4_K_M | 18.55667 | −0.0847% | +0.2709% / +0.2619% |
| HARP-Q dynamic472, single pages | 18.52576 | +0.0820% | +0.1460% / +0.1554% |
| HARP-Q staticmicro, matched budget | 18.83850 | −1.5795% | −1.3493% / −1.3336% |

The candidate beat the external comparator on 243/512 windows and staticmicro
on 352/512. This does not establish long-context, free-generation or
cross-model quality, and is not a matched-latency comparison.

The archived panel SHA-256 is
`d8fc80620098c8f8fb61c23f529e2419d84bae80083b757586f215386a506964`;
the pre-score seal is `5694b949aa29dbb87cec40d1bf3c0c44dec2dc84fe94d010170365a131780b47`.
The GPU-host audit of all external raw logits and independent Mac summary replay
produced identical `quality.json` (`83d280c497122130c4b499e75619c3913e9bd55803802bd85f74ab413e231fcf`).
Use `scripts/audit_qconfirm.py ROOT LANG ANCHOR PIN...` with the 16 ordered
digests under `pins` in that receipt; add `--raw` on the host retaining the logits.
