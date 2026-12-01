# Where does the queued Mistral decoder spend the extra time?

The previous three [queue/full crossover](MISTRAL_DECODE_QUEUE.md) blocks
left a mean gap of 362.71, 476.36 and 417.78 ms per decode token. Even
crediting the queued arm with the entire four recorded host sidecar
sections (metadata, body read, split/verification, packing/staging),
and holding everything else unchanged, leaves 90.03, 199.15, 143.58 ms.
This is an accounting counterfactual, not an intervention: it excludes
indirect changes to CPU/GPU overlap and does not subtract CUDA events.

Before new observations: profile two counterbalanced pairs, QF then FQ,
on the identical qlang fit row and 2 GiB/no-swap scope. Same GPU 0,
prefixes, kernels, checksums, cache admission and qualified prompt as
the nine-scope crossover. No new data, grid search or speed acceptance.
In each isolated process keep the 16-token prompt, two warmups and six
measured width-one positions; do not resample these as independent texts.
Both arms get identical monotonic host brackets around the 224 projection
calls and their nested base acquisition/read/upload. No added CUDA fence.
These are wall intervals of host calls, not pure disk, DMA or kernel time.

Require every logit, route, base tier and byte charge to match the
previously qualified same-arm trajectory; check native completions
against actual selected bands. Sum disjoint intervals and keep the
unattributed remainder. Report the breakdown by projection family and
subphase. Call a family dominant only if its signed contribution is at
least half the positive wall gap in **both** orders. Otherwise keep
the attribution open. No production optimization or new timing claim
based on this instrumented short history alone.
