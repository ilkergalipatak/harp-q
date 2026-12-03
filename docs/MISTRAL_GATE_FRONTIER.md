# Byte-feasibility frontier for real low/high precision choices

Secondary diagnostic, registered after the stratified transport screen,
before inspecting the full [448-group census](MISTRAL_GATE_TRANSPORT.md).
It cannot overturn the primary constant-quality gate. Use its final
emitted sizes, same host budget, nine calls, and original 210 MiB
GPU window on calls 3–6 (zero otherwise). At the high window require
the original exact mixture for **every** group, with HARP retaining
the already purchased even terminals. Low-window calls may omit any
of the 224 terminals, but must still pay all mandatory parents and
middles. All unchanged model weights and both catalogs are charged.

Compute the width of this frontier against two static comparators.
The frozen static cohort is mandatory. Also optimize static cache
membership using the actual encoded lengths: original *GPU* weight per
group is 4,718,592 B (even) or 3,735,552 B (odd); all groups are used
every step; a purchased group can save its actual encoded file length
on each of three warm steps. Sort by descending value within each type
(ties group ID), enumerate all feasible even counts and take the most
valuable feasible odd count. Charge first use, nothing retained across
the budget window. This is an exact optimum **for whole-group static
placement**, not optimal over different codecs or sub-group caches.
Static can derive the corresponding even-layer midpoint from the same
native weights; its bill does not get larger on a low-precision call.

Report the minimum number of (group, low-window step) omissions needed
for a 5% **whole-model** reduction vs each flat path. Credit the most
valuable omissions first as an optimistic bound, not a feasible quality
policy. If impossible even when all 1,120 optional extents are skipped,
say so with the remaining byte gap. If possible, report any residual
budget for keeping terminals on those steps. Use exact integer
comparisons; a rounded 5.00% is not a pass. Distinguish these modeled
counts from the prior real [first-use mixed-history scores](MISTRAL_FIRST_USE_ADMISSION.md),
which missed the external Q4_K_M quality gate. No model accuracy or
latency claim, no new GPU run on the basis of this what-if.

## Result: a rounding error would reverse the decision

Every purchased even terminal actually occupies 987,136 aligned bytes.
Over the five zero-budget calls, suppressing even **all** 1,120 optional
purchases takes HARP from 22,216,065,024 to **21,110,472,704 B**, with
no allowance for quality loss. Other weights and full-precision requirements
in the four higher-budget calls stay fixed.

| Static control (same 210 MiB limit) | Its request bytes | Full-endpoint HARP saving | Best possible low-window saving | Omissions required for ≥5% |
|---|---:|---:|---:|---|
| Original 50-group selection | 22,222,958,592 | 0.03102% | 5.00602% | 1,119 / 1,120 |
| Best whole-group selection by measured bytes | 22,221,410,304 | 0.02405% | **4.99940%** | Impossible |

The second selection uses 219,807,744 B of native GPU slots. Its integer
threshold is **21,110,339,788 B**; HARP is **132,916 B above** it even
without buying a single low-window terminal. This is a narrow but definite
miss for this schedule, not a general impossibility for progressive weights.
Even against the weaker placement, only one terminal can be retained across
all five low-budget calls combined. These are optimistic byte bounds, not
quality measurements. The [prior GPU test](MISTRAL_FIRST_USE_ADMISSION.md)
on 576 development targets gave PPL 19.58172 for the mixed schedule versus
19.28420 for native Q4_K_M; no assertion that low precision is free.

### Could different HARP cache contents rescue it?

Post-census diagnostic, distinct from the registered comparison. All 1,120
distinct native stage frames were priced by *wire bytes avoided per byte of
GPU residency*. The maximum measured ratio is **241/240**. The 224 terminals
already fill exactly 220,200,960 B at that ratio: 221,118,464 B saved per
warm step, 663,355,392 B across the three hits. No other selection of these
native stages can do better, **even if fractional residency were allowed at
proportional credit**: each resident byte earns at most 241/240. Hence the
two HARP floors above also hold when the claimant can reassign that cache.
This is about these frames and their one use per forward; it does not bound
compressed-on-device residency, subframe codecs, other cache pools or workloads.

Replay the [frontier](evidence/mistral-gate-transport.sha256) and separate
[cache certificate](evidence/mistral-gate-cache-certificate.sha256) inside
the original WSL leaf:

```sh
CENSUS_PIN=5db53a63c6ef20f05bd93c558d724e2dea1f00331131b1d94ac3d90b7db02f43 python audit_gate_frontier.py | cmp - frontier.json
python audit_gate_cache_certificate.py | cmp - cache-certificate.json
```

**Decision:** do not chase 132,916 B of padding, retime this codec or loosen
the gate. A different hypothesis changes *which* bytes must be bought:
can a group sometimes execute on the paid parent without buying the middle?
Screen its quality and total cost together, with the same privilege for a
static mixed-precision control, before requesting any GPU timing or new
architecture confirmation.
