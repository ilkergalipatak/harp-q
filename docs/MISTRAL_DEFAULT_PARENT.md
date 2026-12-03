# Mistral default-allocator parent staging

Follow-up to the [rolling-ticket result](MISTRAL_ROLLING_TICKET.md).
The whole-graph control isolated a glibc penalty on the incumbent;
it did not time individual copies or qualify an early ticket at the
default allocator. Keep WSL physical 4090 GPU 0, existing model and
inputs, no download or new cross-family panel.

**Registered before observing the copy results.** On the unchanged
default B graph time only the original authenticated `bytearray(buf)`
calls; tie every call to its stage, real scratch-object identity,
alternating slot, group row, size, and sequential CPU span. Do not
time a mock copy, add a GPU synchronization or claim allocation
time includes free, device transfer, or SSD. Warm row 4 once;
measure rows 40/41, 16-token prefill + eight teacher-forced decodes
each. Check full scores/KV, guest bytes, GPU/host caps and source
receipts; compare each nine-forward sum to the median of the two
previous default B runs of the *same row*. Interpret the screen only
if both observer changes are within ±10%. Call temporary parent
copies material for investigation only if their total measured
duration exceeds 5% of the uninstrumented request in **both**
histories. It is an optimistic screen, not an achievable speedup.
No time from this profile enters a latency comparison.

**Decision after the copy profile, before the new GPU witness.** Parent
copies did not reach the screen, so do not add staging buffers. Isolate
the outstanding question: can the already-tested early ticket itself
work under the default allocator? Earlier default serial profiles
sometimes incurred non-model guest reads in the first measured prefill.
One concrete observer difference: start the same CUPTI tracer before
the existing warm history, not at the first measured prefill. Do not
add a warm history, pre-read files, modify the graph, drop unmatched
bytes or adjust time stamps. Require 4,032 actual pre-measurement
expands and use only the original guarded measured windows. This is a
prospective intervention on observer initialization, not a claim about
the cause of the prior failures.

Use fresh default S and E scopes with the original real-file faults,
source edge readback, strict physical and whole-graph gates. Only if
both pass, open the previously used 12-cell B/S/E timing plan: >5%
median reduction, ≥6/8 requests and non-worse decode p95 against
each control. Only two internal wins qualify for an independent new
native Q4 panel at matched default allocator settings. A rejected
witness is not a time sample and will not be rerun unchanged.

## Parent-copy result

Default glibc, WSL2/ext4, Threadripper PRO 9955WX, RTX 4090
driver 610.88, PyTorch 2.7.1+cu126, batch one, FP32/TF32 off;
same hybrid precision and active device KV as the previous panel.
Full scores, KV, and original guest ledger matched. Host peak
1,501,556,736 B with zero high/max events, sampled board 2,538 MiB.
Every measured forward made 448 verified base and 448 middle
copies in alternating real slots: 1,174,405,120 + 499,122,176 B
= **1,596 MiB**. These are **in-RAM copied bytes**, not additional
SSD reads or H2D. Terminal copies are metered separately.

| History | Paired default B reference (s) | Observer change | Parent copy time, nine forwards | Share of reference |
|---|---:|---:|---:|---:|
| 40 | 12.108 | +0.20% | 333.61 ms | 2.76% |
| 41 | 12.113 | −0.30% | 320.97 ms | 2.65% |

Mean parent-copy time per decode was 36.50 / 34.31 ms respectively.
The observer passed its perturbation check on both rows. Even
eliminating the entire observed interval under a fixed-trace
assumption does not reach the 5% investigation screen. There is no
evidence here to fund a new host buffer or skip packet authentication.
This doesn't rule out different indirect memory effects.

## Default-allocator physical evidence (not serving clocks)

Both fresh witnesses passed. The tracer captured all 4,032 warm
expands per arm, and warm windows were excluded. Each measured arm
had 2,688 verified terminal copies, 52,876,541,952 device-bound B
over 18 forwards, exactly the incumbent address multiset, all
score/KV identities, and no host high/max events. Peak board 2,552
MiB; charged host 1,531,088,896 / 1,531,232,256 B (S/E).
E began 2,496 of 2,688 tickets early, overlapping the next group's
checks on all 2,496 eligible transitions. 2,453 were already
verified at demand. Serial: zero early, ready, or overlapping.
Mean join wait on terminal-reading decode steps: 196.48 → 27.36 ms;
the overlapping service itself lasted longer (177.85 → 202.72 ms).
These are instrumented observations, not request savings.

The ordinary event-fence CPU stamp alone again cannot serve as a
cross-clock proof (62 S / 190 E device end stamps later than that
marker). In every admitted witness the two actual 32-byte device
edge readbacks matched the leased source, the H2D finished before
release and the two D2H events preceded the consuming expand. No
clock-offset correction. Clocks omit diagnostic readback but keep
the CUDA event synchronize/query before scratch release, with whole
score/KV and resource gates retained. Two passing runs after warming
CUPTI do not establish the cause of earlier intermittency.

For descriptive sensitivity, keep both histories from a process block
together when removing one block or resampling four blocks (all
256 draws). This is not the registered decision statistic, a new
quality panel, or an interval covering deployment environments.
