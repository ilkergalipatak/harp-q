# One native decoder change after the compressed-reader profile

The native four-symbol rANS wrapper consumed 60–62% of the sampled high
gate/up group delivery wall time in both layer parities, both orders.
Do not change weights, contexts, file format, entropy tables, GPU
precision, cache, thread count or verification. Replace only the
per-symbol frequency-boundary search with one precomputed 4×4096 lookup
of (frequency, position within symbol range, symbol). Validate the
entire four-frequency row before indexing it. Keep the old entry point
and compare both compiled in the same C++17/O3 shared object on WSL.

Check original and new against independent known input digits and against
each other on truncations, invalid headers, malformed contexts and trailing
data; run native tests on Mac and WSL. Then use exactly the 64 real groups
from the diagnosed path, same code, 4 GiB/no swap host, 4 GiB PyTorch cap,
GPU 0 only. Perform paired old/new timings for each group, alternating
which comes first; reverse group traversal and reverse each group's arm
order in the second round. Warm both on two groups outside the sample,
keep all authentication and charge construction of the lookup on every
stream. Require all 256 FP32 group hashes to match the preceding profile
and >10% reduction in summed group-delivery time in each of the four
order/parity strata before admitting a serving experiment. Report native
wrapper and non-wrapper times; no publication-quality end-to-end,
cross-reader or language advantage on a group microbenchmark.
