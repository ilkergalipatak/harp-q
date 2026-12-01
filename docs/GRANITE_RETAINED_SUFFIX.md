# Can one host prefix slot buy more useful, dependency-safe W8 suffix hits?

Prospective trace-only test. Do not change the router, scores, expert
order, W6/W8 assignments, model or the GPU running the Marian clocks.
Use the same two pinned Granite 64-position rosters and both serial
budgets as the [host admission screen](GRANITE_HOST_ADMISSION.md).
Replay from empty slots for each request. Reconcile the unmodified
per-step paired reads, direct file bytes and submitted H2D against
the physical receipts for 2 warm-ups + 8 scored requests/roster.
Price all 64 positions; report positions 16–63 of the eight scored
requests only, separated by budget and roster.

Drop the last (least frequent) of the 2/4 B-frequency RAM W6 slots in
each layer. Keep all other GPU and host prefix placements unchanged.
Charge two *full padded input+output* last-stage records at 458,752 B
each, one 4 KiB dependency descriptor per expert and up to 4,095 B raw
alignment per layer, against the single 1,277,952-B donor payload:
929,791 B total, no additional GPU slot. Restrict suffix eligibility
to experts that still have a dedicated prefix slot. Choose the two
highest old B-frequency ranks among them; no fitting on either tape.
Fill a suffix only after a real top-two W8 request to that expert.
Only reuse it with its own already-resident authenticated W6 parent;
the suffix is never an executable weight by itself. With the parent
on GPU only the W8 tail crosses H2D; with the parent in RAM all active
stages still cross. The candidate cannot reduce H2D on this design.

Bound this specific exchange as well: keep the same donor and remaining
prefix map, allow all retained parents to be warm for free at position
16 and select two fixed tails/layer from the *future* top-two counts in
that request, warm for free. This is an unattainable lower bound on the
file bill, not a deployable policy or a bound for arbitrary layouts.
Require the causal exchange to save ≥5% of fixed baseline file bytes,
unchanged H2D and a strict file win in ≥6/8 requests in **every** cell
before a physical experiment. Archive losses and stop if the gate fails.

## Fixed exchange result: fewer reads, more bytes

Across all four roster/budget cells, actual fixed triplets matched at
every step. The exchange lost on file bytes in **8/8** scored requests
in every cell. Even the free-initialized best pair for the same donor
could not match fixed. Do not implement this uniform exchange.

| Roster/budget | Physical fixed file GB | Exchanged file GB | Exchange change | Best-case change | Paired reads, fixed → exchange |
|---|---:|---:|---:|---:|---:|
| Regression/tight | 95.639 | 100.328 | +4.90% | +4.88% | 64,042 → 63,441 |
| Regression/wide | 80.585 | 83.819 | +4.01% | +3.12% | 56,315 → 55,409 |
| Confirmation/tight | 95.490 | 99.838 | +4.55% | +4.53% | 64,080 → 63,166 |
| Confirmation/wide | 80.669 | 83.811 | +3.89% | +3.00% | 56,456 → 55,379 |

Positive change here means **more** file bytes. H2D identical per step
for both feasible layouts. The extra misses for a full W6 prefix cost
more than the smaller W8 reads avoided. This rules out this donor/pair
exchange, not skipping some layers or a global allocation across layers.
The [subsequent global allocation](GRANITE_GLOBAL_RESIDENCY.md) tests
that separate question. The WSL and Mac
[exchange report hashes](evidence/granite-global-layout.sha256) matched.
