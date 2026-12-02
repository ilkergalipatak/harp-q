# Dense Mistral V4: can the current GPU placement reach the time target?

**Not just by making prefetch faster.** This is analytical service demand
for the existing V4 bytes and single-request, width-one decode. It is not
a measurement of V4 serving time, a general result for quantization, or a
new head-to-head comparison. Input clocks come from the two historical
[matched Q4_K_M control requests](MISTRAL_EXTERNAL_HISTORY_CLOCK.md);
pool sizes are from the [measured wide live path](MISTRAL_WIDE_LIVE.md).
Different studies are not treated as a single quality–speed point.

Assume all 224 projections execute on GPU, consume complete packed
bodies in the existing representation, no CPU-side projection, no more
compact transport or regeneration, no speculative/multi-request sharing.
Only count known projection bodies, ignoring embedding, head, KV, side
exceptions, headers, padding, maps, stalls and computation. If at most
R useful bytes are already on GPU (including staging/prefetch at the
start), the link must serve at least max(0, demand − R). Allow fractional
perfect residency of exactly the needed bytes. No double charge for
SSD or H2D. Perfect overlap cannot make the link serve those bytes faster.
GPU 0's recorded Gen4 ×16 permits at most **32 GB/s** one-way even if
encoding, PCIe packets and contention are free. Batching or changing
the representation/placement changes the premise.

| Exact payload across 32 layers | Bytes/position before residency |
|---|---:|
| W6 attention | 1,027,604,480 |
| W4 gate | 1,027,719,168 |
| W2 up + W2 down | 1,056,964,608 |
| Mandatory subtotal | 3,112,288,256 |
| Optional 20/60/12/0 bodies, unframed | 409,993,216 |
| Total counted | 3,522,281,472 |

| Hypothetical useful GPU weight capacity | Incumbent link floor | Funded 11-deep floor | With no optional packets |
|---|---:|---:|---:|
| 1,027,604,480 B (historical dedicated pool size) | 77.96 ms | 77.82 ms | 65.15 ms |
| Entire 1,728 MiB process allocator, all donated to weights | **53.45 ms** | **53.31 ms** | 40.64 ms |
| Entire 2,560 MiB project board allowance, all donated | 26.19 ms | 26.05 ms | 13.37 ms |

Actual historical 4 GiB Q4 means were 58.16 / 57.37 ms. A 10% improvement
targets 52.34 / 51.64 ms. Even the whole 1,728 MiB allocator is insufficient
for the 12-deep route **under these assumptions**. At the old pool size
one would have to keep, compute off-device, or otherwise avoid transporting
at least **819,665,448 / 842,349,414 additional bytes per token** merely
to fit those two link deadlines. A floor below a deadline is not evidence
that it can be met. The 2 GiB host case has different historic Q4 clocks
and potential storage bottlenecks; the wide-case exclusion is enough to
reject this layout as a route to the joint two-budget claim.

**Next decision:** before another W2 or router sweep, microbenchmark the
actual packed gate (not an ordinary RTN or old MC1 kernel) at batch one
directly in host RAM. Its weights alone cover 1.028 GB/token. Check parity,
input/output transfer, CPU compute and two host residency budgets; compare
with the published physical host-parent [baseline](MISTRAL_RAM_PARENT_SPLIT.md).
Do not change the accepted quality gate. A fast CPU gate is not sufficient
for full-model success; a slow one would argue for a different placement
or representation before building another serving implementation.

## Evidence and replay

Sources and result hashes: [WSL ledger](evidence/mistral-paired-v4.sha256).
From a checkout with `PYTHONPATH=src:scripts`, use `d` =
`mistral-refinement-regret-v1`, `panel` = `mistral-conditional-up-v1/panel`
and `fit` = `mistral-w4-activation-v1/panel/fit.npy`:

```sh
python scripts/audit_upstream_cross.py "$d" "$d" "$panel"
python scripts/audit_paired_correction.py "$d" "$d" "$d" "$fit" "$panel" --missing
python scripts/audit_correction_geometry.py "$d"
python scripts/audit_causal_gain.py "$d" "$d" "$fit" "$panel"
python scripts/audit_rotated_up.py "$d" "$d" "$panel" --raw
python scripts/audit_v4_link_floor.py "$d" "$root/mistral-wide-live-v1" "$root/mistral-external-history-v1"
```
