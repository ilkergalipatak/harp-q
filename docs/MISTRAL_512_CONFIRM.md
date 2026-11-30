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
