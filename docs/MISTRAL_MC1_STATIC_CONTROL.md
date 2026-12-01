# What does adaptive page selection buy on the same MC1 weights?

The [mixed-position systems experiment](MISTRAL_MC1_TWO_READY.md) changes
when a mandatory packet is fetched. A static selector could share that
packet too. It does not test a quality advantage of adaptive precision.
This protocol isolates page selection; it does not retune the quantizer
or relax the latency gate.

## Frozen comparison

Use the same [down-only MC1 pack](MISTRAL_DOWN_CELLS.md), complete
Mistral-7B, shared weights, certified W4 base and designated down depths
in both arms. Every up projection receives the same **59 eight-page
bands** (472 pages per layer/position) in number, not necessarily in
identity. `micro` selects them from the current activation.
`staticmicro` uses the existing per-layer training calibration vote;
fix its IDs before scoring, never derive them from a held-out activation.
No new weights, external text, fit or parameter sweep.

1. Replay the two *existing* MC1 development arms (64 WikiText-train
   windows of 64 targets; prior experiment compared quantizers within
   selector). Report paired dynamic-minus-fixed NLL, PPL change,
   window wins, one-sided 95% upper bound using 10,000 paired window
   draws (seed 620472). This is descriptive. Do not select, retune or
   omit the fixed arm based on its development result.
2. Score the missing fixed MC1 arm on **all** 512 WikiText and 512
   Shakespeare windows from the sealed external study. Reproduce MC1
   dynamic chunk zero per source and score fixed chunk zero twice to
   check identity; bind every chunk's inputs and original calibration,
   ordered fixed selection and all 32 requested down depths. Reuse the
   verified dynamic and Q4_K_M references for all windows. These are
   already studied texts, not a new holdout. Never pool the two sources.
3. Within each source, group the 512 paired window means into the
   original 32 contiguous strata of 16. Resample 32 strata 10,000 times,
   seed 620474. Claim incremental quality over the calibrated fixed
   control only if the one-sided 95% **upper log-PPL ratio of
   dynamic/fixed is below zero on both sources**, and dynamic still
   passes the registered +1% margin vs Q4 on each. Report fixed vs Q4
   against the same margin, absolute PPLs, bounds, window/stratum wins
   and failures regardless of direction. No quality conclusion from
   the small scheduling pair.
4. Do not price static as forced reload. In a later *physical* ablation
   its unchanged page set may retain the verified bundle in the existing
   compressed scratch; invalidate on layer or parent-chain change.
   Compare both placements at the same two cgroup/allocator limits,
   disclose any extra stored index/weight files, and price real misses,
   submitted H2D, memory and clocks separately. Until measured, the
   two quality arms' equal page quota does **not** mean equal I/O.

## Existing development scores, re-audited

Same MC1 weights and 4,096 targets: PPL was **18.0697 dynamic vs
18.2406 fixed**. Paired mean dynamic-minus-fixed NLL was −0.009412
nat/token, or −0.937% PPL; the one-sided upper bound was −0.437%.
39 windows improved, none tied, 25 worsened. Both arms executed 224
projections and selected 472 pages per layer/position. This is a
within-pack contrast, not two trained models and not a new GPU run.
Mac and WSL reproduced the same JSON from `down-cell-dev-v1/cells/result.json`
using `scripts/audit_mc1_selector_development.py DOWN`.
[Evidence](evidence/mistral-down-cells.sha256). The existing external
study scored only the dynamic MC1 arm: the comparative result over
both 512-window panels remains **open**.

## How to reproduce the external control

Use the original two sealed panels, original MC1 pack, layer depths and
calibration map from the [external down experiment](MISTRAL_DOWN_CELLS.md).
On the isolated GPU 0 WSL host set `HARPQ_DOWN_CELL_PIN` and
`HARPQ_SECOND_SEAL` to the published pack and Shakespeare seal.
`DOWN/static-mc1-v1/external-v1/src` is the frozen worker checkout.
Each chunk contains 64 rows of 65 IDs (64 inputs and 64 shifted targets).
Use the registered order from `harpq.mc1_selector_contrast.jobs()`; never
reuse an output directory. The following is the command for **one** arm:

```sh
bash scripts/run_mistral_cells_wsl.sh cells "$ROOT" "$DOWN" "$PANEL" \
  "$MODEL" "$ORIGINAL_PACKS" "$CRC_SO" "$LANG/fit/maps.npz" "$PY" \
  down "$SOURCE" "$CHUNK" "$TAG"
```

`SOURCE` is `wiki` or `play`; binary panels come respectively from
`CONFIRM/panels` or `CONFIRM/second-source-score-v1/panels`. Seal the
worker source archive and all six control receipts into `controls.sha256`
before releasing the remaining chunks. The `--controls` audit requires
all six, with byte-bound historical references, matching ordered band
hashes, per-window scores and down depths in distinct cgroups. A duplicate
is an identity check, not additional evidence for a quality sample.
Then seal the source archive and the full 20 result receipts in
`scores.sha256`. Keep the pinned development JSON alongside these ledgers.
The CPU auditor needs the historical receipts and maps, not model weights:

```sh
PYTHONPATH=src:scripts python scripts/audit_mc1_static_external.py \
  "$DOWN" "$EXPERIMENT" "$CONFIRM" "$LANG" "$ANCHOR" "$CONTROLS_SHA" --controls
PYTHONPATH=src:scripts python scripts/audit_mc1_static_external.py \
  "$DOWN" "$EXPERIMENT" "$CONFIRM" "$LANG" "$ANCHOR" "$SCORES_SHA"
```

## Physical comparison: what to expect before timing

Replaying the [sealed row-256 midpoint generations](MISTRAL_MC1_REPLICATION.md)
gives a concrete prediction for two real 16-token prompts and up to four
emissions. These are **not** the 1,024 quality windows. On each physical
tape price one 1,933,312-byte compressed scratch slot for **both** selectors.
A hit requires the same layer, authenticated W4 ancestry and entire sorted
set of 472 pages. Sharing a subset is not a hit. No added file, no second
slot, no retention across requests. No active KV goes to storage.

The existing dynamic worker really loaded 512 optional bundles in prefill
and 32 per decode. Its observed sets give **zero** hits even if allowed
the slot. On the fixed plan the same request order gives 32 misses and
480 hits during prefill, then 32 misses and **zero hits on every decode
step**: the next use of a layer is separated by the other 31 layers.
Conditionally on the same work geometry, prefill file/H2D would be
4,974,051,328 / 4,860,280,832 bytes vs measured dynamic
5,902,041,088 / 5,788,270,592; a difference of 927,989,760 bytes
(885 MiB) in each direction. Forecast steady-decode difference: zero
payload bytes, **not** necessarily zero time; extent count and selecting
the rows still cost time. No physical fixed read, latency or new quality
result is obtained by this calculation.

Repeat with `scripts/screen_mc1_selector_slot.py DOWN CONFIRM LANG ANCHOR`.
It revalidates the four archived physical tapes and the two original
oracles, including the distinction between decisions at issue time and
recomputing the full history. Mac and WSL reproduced the same report.

Next physical qualification: keep row 256, 16 prompt IDs and the four-token
horizon; allow natural EOS and disclose any shortened or divergent trajectory.
Run a fixed dense independent oracle per source, forced-reload fixed
as the numerical control, and fixed/dynamic with the same one-slot allowance
at 2/4 GiB host, zero swap and the original 1,728 MiB Torch allocator
ceiling. Check every ordered page, issued score against its **own** oracle,
per-phase queue receipts, actual file/H2D charge and peak memory. Require
fixed retained vs reload bit equality at both caps and no change to the
old dynamic outputs. Do **not** require fixed and dynamic to emit the same
text. Only after this admission compare fresh counterbalanced READY-to-token
clocks; report prefill, first token, subsequent intervals and completion
separately. Keep this two-prompt systems evidence distinct from corpus quality.
