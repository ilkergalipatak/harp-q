# Does selected expert read-ahead reduce ongoing latency at 64 positions?

Register before seeing longer outputs for the eight scored prompts. Reuse
the two warmups and **zero-based scored prompts 2–9** of the frozen 16-prompt
context32 panel, in that order. None of the eight was in the two-request
[64-position pilot](GRANITE_FULL64.md); their 32-position histories are known.
Generate fresh 64-position publisher-weight dynamic W6/W8 oracle records
for all ten, independently confirming their first 32 positions. Every real
request starts with 16 IDs, self-feeds 48 more, no EOS truncation. No new
assets. This is a systems workload, not a language-evaluation holdout.

GPU 0 only, WSL2/ext4, batch one, fixed certified paired reader and identical
worker executable within each budget. S = serial, A = stage the *next already
selected* expert in this layer. Host / tracked-device caps 224/288 and
384/320 MiB, zero swap. Qualify tight S,A then wide S,A. Require all 640
full-vocabulary rows, greedy choices, ordered routes, depths, tiers, actual
file ranges/H2D, same numerical and traffic identities within caps, and no
growth of tracked peak. For A demand measured submit == consume == independently
eligible nonfirst selected expert count at **every** step. At the first failed
qualification do not start clocks or substitute prompts. Preserve failures.

Only after a successful independent qualification replay run eight new
processes in a single boot, without overlap: tight SAAS, wide ASSA. Each
temporal repeat uses the same ordered sequence, cache reset per request;
exclude the first two requests and positions 0–15. Compare mean and p95
host monotonic decoder-step time (not TTFT or whole-client time), 384
continuation steps per period. Preregistered pass per cap: both pooled
A/S ratios ≤0.95, both adjacent mean ratios <1, ≥6/8 prompt mean wins.
Also report the paired 8-prompt-cluster one-sided 95% bootstrap upper mean
ratio (5,000 PCG64 draws, seed 620458), order-pair ratios, actual bytes,
tracked GPU and host peaks. Timing does not establish quality vs BF16,
total WDDM VRAM, physical NAND bandwidth or external speed superiority.
