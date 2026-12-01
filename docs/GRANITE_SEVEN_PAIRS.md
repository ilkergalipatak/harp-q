# Granite: does sharing survive the remaining seven request pairs?

Prospective systems replication of [the two-prompt pilot](GRANITE_TWO_READY.md).
Use Granite-3.1-1B-A400M-Base on WSL2/ext4, RTX 4090 GPU 0 only, the
already qualified 224/288 and 384/320 MiB host/tracked-device binaries
and exact frozen maps. No new weights, data, model knobs or cache tuning.

- Use adjacent pairs 1 through 7 of the 16 scored cert-clock prompts
  (zero-based). Pair 0 was exploratory and is never pooled. These are new
  two-request service clocks, not unseen language evaluation data: the
  offline overlap screen already included the panel. No re-pairing,
  replacements, length filtering or retrials based on outcomes.
- Each lane consumes only its 16-ID prompt and its own greedy outputs,
  independently stopping at EOS or 16 generated IDs. Both policies retain
  the same weight-cache placement across ready requests, with private device KV.
- First run one detailed paired qualification per pair and budget (14 scopes).
  Require exact 49,152-way scores, all 24 ordered top-eight routes,
  feedback and selected-only per-expert traffic against the pinned
  single-request reference. Seal all fourteen before timing. Keep failures.
- In 56 fresh model-ready processes, repeat both arms in both request
  orders for every pair/cap. No warm-up and no external startup time;
  include prefill, self-feeding, score/route witnesses, reads and copies.
  Periods 0–3 are serial/paired/paired/serial for tight, the inverse for
  wide; reverse lane order in periods 2–3. Sweep pairs ascending in even
  periods and descending in odd; alternate the first budget by pair/period
  parity. No concurrent GPU job. Re-audit scores, routes, physical direct
  file counts and offsets, H2D, residency and stops at each measured step.
- Primary: emitted IDs / total native makespan, summing numerator and
  denominator over measured scopes within each arm. Paired/serial throughput,
  not a mean of per-token ratios. Use pair, not token or repeat, as the
  resampling unit: 5,000 paired cluster bootstrap draws, seed 620432, take
  the 5th percentile as a one-sided descriptive lower bound.
- For **each** budget require at least 6/7 pair throughput wins, pooled
  ratio >=1.05 and lower bound >1, and fewer expert file and H2D bytes in
  every pair. Report results even on failure. Report both-order wins, mean and
  p95 within-lane ITL, queue-inclusive TTFT by service position, per-request
  completion, peaks and actual bytes. No inference of single-user latency,
  full service startup, competition with an external engine or quality vs BF16.

Secondary physical accounting, registered before examining the breakdown:
decompose each *measured* serial-minus-paired file/H2D bill into W6 prefix
and W8 extension. With this fixed non-evicting placement, a resident W6
prefix is admitted only once per distinct expert in either process. Only a
co-selection outside the GPU **and** RAM W6 map can remove duplicate W6
file bytes; a co-selection outside the GPU map can remove a W6 H2D. A W8
suffix is never retained and is shared only when **both** lanes place that
expert in their top two. Count equal W6, mixed-depth and equal W8 demands,
split by tier on the independent single-request routes; ignore solo tails.
Require predicted and measured deltas to agree byte-for-byte at each pair,
cap and order; if not, do not attribute traffic. No attribution of elapsed
time to individual stages, and no comparison with a new all-W8 policy.

The Mac-side numerical forecast was sealed while the last clock round
was still running, without reading any of its workers or the new
qualification: SHA-256 `9221789546c283b5bfd5f60cbe6382fff89bf2fdba553dbf7f34a4933bd685e2`.
Only the old single-request reference logits (to determine EOS), routes
and frozen W6 placement enter `scripts/audit_granite_seven_planes.py CTX`.

### Technical interruption (before the second epoch)

The WSL guest restarted in the final period. Its console listed 47 clock
receipts, but the last **two** scope JSONs were zero bytes after restart;
one further directory had no receipt. Hashing all four files of every
earlier successful worker found 14 intact qualifications and exactly 45
intact clocks. No completed measurement was inspected for performance
or selected for a retry. Preserve the original directory and log
(`cadc99ab57f543650d1f6bd1ba4648d52b1c2c91855c2c38e213571234ce7cbd`).
Use a fresh sibling folder, copy the intact records unchanged, retain the
three unusable attempts under `interruption/`, and execute only positions
46–56 in the original order on GPU 0. No changed model, map, binary or
cap. Check unique process scopes and preserved raw witnesses throughout;
monotonic ordering is checked separately on either side of this one
registered reset. Do not splice monotonic timestamps across boots.
Report this as a two-epoch recovery, not 56 uninterrupted clocks. As a
sensitivity check show ratios from the forward request order alone
(periods 0–1, all 7 pairs, both policies,
all before restart); do not pool this check as additional observations.
