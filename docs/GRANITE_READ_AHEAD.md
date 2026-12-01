# One selected expert ahead, batch one

Registered follow-up to the [certified read profile](GRANITE_CERT_PHASES.md).
Keep the W6/W8 decoder, weights, maps, O_DIRECT file layout and frame table
unchanged. A single background host reader stages at most the next expert
in the current layer's already known sorted top eight. No lookup into a
later layer/token, no additional retained experts or device allocations.
Read the full requested prefix on miss, only the suffix on held W6→W8,
and nothing on a held W6 hit. The main thread checks the actual identity,
prefix, certificate and dependency before use. No silent synchronous retry.

Run direct file controls for all prefixes, suffix, missing/short/corrupt
and wrong-identity packets in a private fixture. Then run a fresh
read-ahead qualification at both 224/288 and 384/320 MiB (host/tracked
device, no swap) on the same single-request certified wave 0 as the
profile. Verify exact score, route, input, body traffic, actual open/read/
offset counts and no device growth against the archived real worker,
including each layer's selected experts. Require actual asynchronous
submissions and consumptions, equal to the independently counted eligible
nonfirst experts. Within each pair of projections, do not count two reads.

Only then time *the same new binary*, baseline serial vs lookahead, in
eight separate processes: tight ABBA, wide BAAB, A=serial, B=lookahead.
Each wave starts at cold expert cache per request with two warm-ups and
eight measured original requests in unchanged order. Primary outcome:
mean and p95 time of positions 16–31 (128 continuation calls per period).
Report time ratios for the two neighboring opposite-arm pairs and paired
per-prompt mean wins. Internal pilot speed gate: at both caps the pooled
mean and p95 ratios must each be ≤0.95, both adjacent mean ratios <1 and
at least six of eight prompt means improved. Keep failed admissions,
partial periods and negative results. No speed inference from a profile,
fixture or overlapping submission count; no external engine or new
quality panel. CPU/Mac tests do not time NVIDIA.

Before inspecting the clock results, freeze a secondary robustness check:
resample **eight prompts**, keeping both temporal repeats and all sixteen
continuation steps together. Compute the one-sided 95th percentile of
5,000 paired bootstrap mean ratios (NumPy PCG64, seed 620451), the
leave-one-prompt-out ratio range, and cgroup peak/max-event counts per
physical period. A max event is a memory-limit encounter, not swap, OOM,
or a measurement of time spent reclaiming. Do not change the primary
decision using this diagnostic. If both primary gates pass, repeat the
unchanged test on the remaining eight systems prompts (certified wave 1)
in separate scopes; otherwise retain the negative result and examine
where the hoped-for overlap was lost. Neither wave tests language quality.
