# Next native Granite memory-envelope test (registered, not a measured result)

Only after the 16-prompt primary study: keep its frozen IDs, greedy
histories, weights, arithmetic, frequency order, seeded order and reset
semantics. Test **224 MiB host, no swap; 288 MiB engine allocation limit**
(not total board VRAM) against the previous 384/320 envelope. At the new
limit allow only **one GPU and two RAM** W6 prefix slots per layer; no
expert preload or W8 retention. A failed allocation is an admission failure;
do not adjust the cap or replace a prompt after seeing an outcome.

First, use the existing chronological routes and authenticated geometry
to forecast traffic. Demand that the same forecast reproduces the prior
measured 2/4-slot file and H2D totals per prompt before quoting the 1/2-slot
numbers. A forecast does not establish host or device admission, physical
reads, latency, or quality against an external engine.

Then require a real, probe-enforced 288 MiB CUDA guard and fresh 224 MiB
host groups for zero, frequency and equal-slot seeded controls. Gate on all
scores, routes, prior tiers and byte counts at all positions. Reuse the
16-prompt traffic and ABBA clock thresholds unchanged. Separately report
absolute latency at both memory envelopes, not just percent improvement
over a different zero control. Run no other GPU study during timing.
This would test a second point on the *same-engine* memory/latency curve;
it cannot establish superiority over a quality-matched external runtime.

## Offline forecast after the primary clock (not a GPU result)

Inputs: the [primary study's](GRANITE_WORKLOAD16.md) 16 sealed oracle
routes (exclude the first two warm-ups), the same sealed frequency/seeded
orders and measured per-request byte bills from `final.json`. For each
request and each placement, `harpq.granite_rtn_placement.replay` with
the old 2/4 slots (zero: 0/0) first reproduced **both** measured totals
exactly on all 48 request/placement pairs. Rerunning it with 1/2 slots
(zero still 0/0), with no new model forwards, predicts:

| Placement at the tighter envelope | Expert file MiB, 16 requests | Expert H2D MiB |
| --- | ---: | ---: |
| Zero | 32,592.00 | 28,224.00 |
| Seeded | 30,849.66 | 27,773.06 |
| Frequency | 28,044.19 | 26,556.75 |

Frequency beats both controls on both predicted metrics for 16/16
requests, but saves fewer bytes than at 2/4 slots. Admission, actual
file/H2D traffic, numerical parity and decode latency at 224/288 remain
untested. Do not substitute this table for the physical experiment.
