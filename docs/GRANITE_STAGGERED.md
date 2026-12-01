# Event-triggered arrival: do two Granite requests still share real packets?

Use the unchanged full Granite native decoder on WSL2, GPU 0 only.
The second request is ineligible until the first has emitted its first
ID (after processing input position 15). Never idle to form a batch.
After release both lanes advance by one position per tick until EOS or
16 emissions, then finish any remaining lane alone. There is no new
expert prediction, precision or KV sharing. This is a deterministic
arrival event, **not** a network traffic or randomized arrival model.

Before a GPU run, freeze the [original pilot](GRANITE_TWO_READY.md) pair
0 and the seven [previous adjacent pairs](GRANITE_SEVEN_PAIRS.md), both
lane orders, no new model, prompt or download. Replay actual ordered
routes and score-derived stop positions. Retain the real static slot map
from cold entry through the entire pair. Compute file and H2D bytes for
all prompt and emitted-token work, for warm-cache serial, simultaneous
and staggered schedules. First reproduce every per-pair physical serial
and simultaneous byte bill exactly, both caps. Report the pilot separately.
Admit the physical pilot only if the other seven pairs save both kinds
of bytes in both orders in every pair/cap and pooled reductions are at
least 5% at both caps in both orders. Do not move the offset if it fails.

If admitted, run pair 0 at 224/288 and 384/320 MiB host/tracked GPU
in four fresh full-trace scopes (serial vs staggered) then eight
independent compact clocks. Within each cap run the existing balanced
four periods, forward then reversed, with staggered replacing simultaneous.
Require exact independently qualified vocabulary score bits, ordered
routes, model-chosen next IDs, all native read sizes/offset sums and
H2D bills, no swap, and both clock orders matching forecast bytes.
Compare aggregate throughput and *both* lane positions' TTFT/completion
from their own arrival, and pooled ongoing ITL (mean/p95); the second
arrival is timestamped at the first lane's first emission **even in serial**.
No artificial sleeps. A single registered pair is a physical pilot, not a
population latency or journal-quality superiority result.
