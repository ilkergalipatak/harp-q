# Single-request next-expert read: is there time worth hiding?

Before introducing a second read buffer or changing the native I/O path,
measure the **current certified reader** with one active request on GPU 0.
The [old phase breakdown](GRANITE_PHASES.md) used the slower, pre-certificate
validator. Do not transfer its percentages to the new decoder.

Use the existing first qualified wave from `frame-cert-v1` (two warm-ups
and eight scored prompts, 16 continuation steps each), unchanged requests,
trained frame table, W6/W8 router, maps and original two budgets. Run one
fresh phase-enabled pass at each cap in isolated, no-swap scopes. Reconcile
all score, route, history, I/O and observed range receipts against its
uninstrumented certified control. The certified build has no *extra* W8
terminal parent rehash: require the corresponding counter to be zero.
Use disjoint host phases; GPU event durations are a separate timeline.
No inference that instrumentation itself accelerates inference.

Report mean host time in actual pread, metadata, validation, copy and
wall time, and each prompt's read share. If actual pread occupies at least
10% of aggregate continuation wall time at **both** caps, trial a single
additional file read for the *next already selected expert in the same
layer* while processing the current one. Otherwise don't pursue a
two-budget read-only overlap claim on these traces. This threshold
screens opportunity, not realized latency; some pread time may already
overlap device work. Any later worker must read no unselected experts,
introduce no future-token prediction, keep KV resident, charge host
buffers, preserve exact outputs/fallback and measure actual inter-token
latency, not only throughput.
