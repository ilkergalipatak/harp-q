# Does smaller-ahead beat larger-serial when either cap goes first?

Prospective same-GPU test of the [prior, order-confounded crossover](GRANITE_READ_AHEAD.md).
T = 224/288 MiB host/tracked GPU with one selected expert read ahead;
W = 384/320 MiB, serial. Compare deployment configurations, not just RAM
or just the host thread. No new models, native code, settings, prompts,
or candidate selection. Before launch replay both previously sealed passes.

Eight fresh single-request processes in four **adjacent matched pairs**:
`wave0 WT | wave1 TW | wave1 WT | wave0 TW`. Thus each set of eight scored
prompts sees each order once. Each process: original two warm-up requests
then eight 16-ID prompts, native self-fed 16-step continuation. Unchanged
expert cache reset, file certificates, GPU 0 lock, idle checks, original
caps and zero swap. Same wave is not an independent new quality panel.

Verify fresh score bits, ordered routes, generated history, authenticated
file ranges, staging counts, actual H2D, caps and real peaks in every scope
against its own admitted arm. Require strict scope order, one boot, distinct
scopes, no overlapping intervals. **Gate:** in each of four adjacent pairs
T/W mean and p95 continuation ratios must both be ≤0.95; in each wave
all eight prompt means pooled over its two periods must improve; all
T peaks must be lower than all W peaks at both host and tracked device.
Report all four pairs, absolute times, bytes and peak ranges including
negative results. No replacement of failed periods or new threshold.
This cannot establish total WDDM VRAM, a quality gain, other hardware,
external speed superiority or performance for longer requests.
