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

## Result: down projections dominate both orderings

Existing Mistral-7B-v0.1 packages, Windows/WSL2 ext4, RTX 4090 GPU 0,
driver 610.88; four fresh 2 GiB/no-swap processes, CUDA allocator cap
1,728 MiB, batch one. All 3,072,000 logits, all selections and byte
receipts match the sealed trajectory for each arm. In each of the 36
forwards the 224 host intervals and the residual close to wall time.

| Block | Q/F mean, ms | Q−F wall | Down | Up | Gate | Attention | Outside |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q then F | 2485.50 / 2061.66 | +423.84 | +408.20 | +105.80 | −23.05 | −65.75 | −1.37 |
| F then Q | 2491.97 / 2042.04 | +449.92 | +412.80 | +111.87 | −16.23 | −58.26 | −0.25 |

Signed host milliseconds per measured token; rounding may affect totals.
For down projections, base read calls favor Q: 395.50 vs 537.29 ms,
394.67 vs 534.60 ms respectively. The part of the enclosing down call
**outside base acquisition** costs Q an extra 550.91 / 553.58 ms. That
part includes ranking, selected reads and verification, staging, launch
and any GPU wait visible to the CPU. Do not assign the entire amount to
ranking or assume all of it can be hidden. Subsequent GPU work may surface
at a different call. A separate [order intervention](MISTRAL_RANK_OVERLAP.md)
tests one specific dependency on actual activations.

Recovery: `full-history-v1/decode-queue-v1/projection-clock-v1`.
`scripts/audit_projection_clock.py OLD_DECODE_QUEUE_ROOT PROFILE_ROOT
FOUR_SHAS` in chronological Q,F,F,Q order. Mac replay of all records and
raw arrays is byte-identical. Source `17008b7`; [hashes](evidence/mistral-projection-clock.sha256).
