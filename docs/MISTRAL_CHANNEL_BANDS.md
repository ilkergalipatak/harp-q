# Paid SwiGLU channel groups on dense Mistral

Development protocol fixed before scoring. Donor: [the W4 calibration
study](MISTRAL_W4_ACTIVATION.md). No new weights, text, publication
reserves or change to the production format. GPU 0 only.

Keep attention W8, diagonal gate W4, up/down G2; keep all 32 exact down
pages (exact coordinates at both endpoints). First compute the cheap up
projection. For **each token**, score contiguous 128-channel groups by
sum of squared SiLU(gate) × cheap-up activations. Ties favor lower
indices. Fetch the W4 up child for the selected rows and T4/T6/T8 down
children for matching columns. Unselected channels still compute from
the W2 parent. No exact-up or next-token labels in the selector.
Primary: 8 of 112 groups. At the 4 GiB placement this consumes
266,338,304 mandatory frame bytes and 146,800,640 optional frame bytes
per warm token (no credit for residual cache hits). Gate/up both W4
with G2 down already costs 780,271,616 before any refinement.

Test base, fixed eight groups (rotating by layer), adaptive 8/28/56,
unstructured top-1024 scalar channels (diagnostic, **not** the same
physical cost), dense W8-down control and an all-groups algebra check.
Primary success requires positive improvement over both base and fixed
8 (paired upper 95% NLL < 0), upper relative PPL vs external Q4_K_M
≤+1%, and the 430,000,000 guest-byte screening target. Do not infer a
speedup from savings. Disclose all arms even if negative. Fixed 64
development windows, 16 input positions excluded, 3,072 continuation
targets; reuse the registered window bootstrap. Restore dense W8-down
scores against the previous experiment.

For a physical witness, export the first scored token in development
row 0 at each of 32 layers: inputs, route and expected up/down outputs.
Independently replay selected up rows and transposed down-column packets
on those real inputs. Authenticate the W2 parents, each selected chain
and sparse exact coordinates. Separate compulsory parent/attention
traffic from child traffic, warm-up from steady state, guest reads from
host-to-device copies, and a layer replay from a live end-to-end token.

After the quality run, before timing: replay the actual row-0 position-16
extent list under both host caps (4/2/2/4), eight direct readers, six
sweeps per fresh process, first excluded. Include all nonresident
attention and FFN parents from the unchanged allocator. No compute
while timing. Separately replay the scalar selector on its own hidden
states to count how many real 128-wide bands it would touch (all 3,072
scored tokens). Confirm its saved scores, do not fit another selector.

Follow-up fixed before coalesced timing. The same route buys exactly
four equally sized leaves for a band (up T1 and down T1/T2/T3). Try
storing those four unchanged frames consecutively. No new metadata in
the inference body; separately charge the offline hash catalog, and
do not assume a controller-level operation count. Verify coalesced GPU
operator outputs against separate ranges. Then interleave fresh
unbundled/bundled, both caps, two processes each: 4U,4B,2B,2U,2U,2B,4B,4U.
Use the same eight-reader harness, explicit ext4 direct ranges, same
2 MiB maximum request and same warm parent set. Report means/p95 and
per-pair changes even on regression. No decoder speed claim.

Replication fixed after that single route: blind replay the bands8 model
alone to capture every actual route and reproduce its logits. Test
(row, input position) = (3,17), (11,24), (19,31), (27,38), (35,45),
(43,52), (51,59), (59,63), none the original witness. Four scopes
per cap in the same layout order as above. Per scope: one unmeasured
warm-up on the original row-0 route; measure each new route once,
forward order in the first process, reversed in the repeat of the
same cap/layout. Keep the weight residency fixed and give neither
layout credit for optional cross-token cache hits. Report paired means,
tail and number of routes improving; no repeat-until-lucky stopping.

## Decision and results

**Keep joint physical placement as an experimental I/O result. Do not
promote the eight-band quantizer.** It meets the 430 MB guest-read screen
at 4 GiB, substantially improves over spending the same bytes on fixed
groups, and misses the external language-quality margin. The two findings
are separable: bundling did not change any weight or selected group.

| Refinement rule (gate W4 throughout) | Development PPL ↓ | Upper 95% relative PPL vs Q4_K_M |
|---|---:|---:|
| W2 up/down only, with exact down pages | 2849.763 | +29197.90% |
| Fixed eight bands | 1044.445 | +10889.06% |
| Adaptive eight bands, primary | **16.100** | **+39.62%** |
| Adaptive 28 bands | 13.875 | +18.48% |
| Adaptive 56 bands | 12.783 | +8.33% |
| Top 1,024 individual channels, non-deployment diagnostic | 12.964 | +10.08% |
| Dense W4 up / W8 down | 12.000 | +0.93% |
| Historical external Q4_K_M, same targets | 11.973 | reference |

The primary beat both base and fixed-eight on **64/64 paired windows**;
against Q4_K_M it won only 2/64. Its mean relative PPL gap was +34.47%
(upper +39.62%, target ≤+1%). Selecting eight bands captured an average
34.58% of provisional activation energy across layers vs 10.21% for
fixed eight. Refining all channels by a residual dot reproduced the
dense endpoint: zero argmax changes on 3,072 scored targets and maximum
absolute target-NLL difference 0.0000335. The direct dense endpoint
reproduced the previous score arrays exactly. The 64 windows are the
existing WikiText-2 **train-split development** panel. No independent
publication documents, no target labels in routing, no new downloads.

### Is the disk saving real?

Yes for the tested requests. The eight-group additions cost **146,800,640
framed bytes/token** across all 32 layers. At 4 GiB the unchanged mandatory
attention/gate/up/down placement adds 266,338,304 B; at 2 GiB it adds
2,066,743,296 B. The complete totals of **413,138,944** and
**2,213,543,936** exactly matched the guest direct-read charge in every
one of the 144 original, layout and varied-route sweeps including
warm-ups. The uniform W8-down alternative needed 2,306,867,200 B at
4 GiB, but also delivered much better language quality. Pages for the
32 exact down overlays are resident in the steady-state calculation;
the physical operator witness actually paid 131,072 B for those pages.
Both host caps explicitly exclude swap. The 2/4 GiB limits are host
worker limits, not the RTX card's physical memory capacity.

**GPU operator witness.** On row 0, position 16, all 32 selected
eight-band lists were recovered from the supplied real gate activations
and the up projection recomputed with the actual W2 weights. In the
separate layout the worker opened exactly 1,024 optional ranges for this
token; in the joined layout 256. The projection outputs (up, activated
input, down) were bit-identical between layouts on GPU. Maximum relative
L2 difference against the batched quality reference was 1.25e−6; maximum
absolute down-output difference was 3.82e−6. This is a per-layer
intervention on real model inputs, **not an end-to-end generation
latency**. Loaded G0 parent costs in that isolated operator witness are
not warm-cache savings.

The joint format stores four immutable 143,360-byte frames (one up
row group plus three down column refinements) as one 573,440-byte
extent. A down band's parent binds the corresponding G0 column slices.
The offline joint catalog holds 1,226,162 B of JSON in addition to the
977,160 B column catalog. The timings exclude metadata admission and
CRC checks; integrity is checked outside the timed storage loop and
separately by the GPU witness. The .joint bodies occupy 2,055,208,960 B
for a complete second layout; not extra serving RAM. No source weights
or large artifacts are in Git.

### Same bytes; how much does co-location help?

Eight readers, WSL ext4, true O_DIRECT, maximum 2 MiB per syscall.
Each number below is from the **eight distinct token routes** specified
above and their reverse-order repetitions (16 timed observations per
cap/layout). Each fresh process excludes one physical warm-up. The
same nonresident parent set is present in every within-budget pair.

| Host cap | Actual bytes per token | Syscalls separate → joint | Mean separate → joint | p95 separate → joint | Mean change |
|---|---:|---:|---:|---:|---:|
| 2 GiB | 2,213,543,936 | 2,078 → 1,310 | 310.90 → 299.70 ms | 312.01 → 301.89 ms | −3.60% |
| 4 GiB | 413,138,944 | 1,152 → 384 | 69.22 → 56.48 ms | 71.32 → 56.62 ms | −18.41% |

All eight paired route means and all 16 replicate comparisons improved
at each cap. The separately timed original route gave 311.54 → 298.89
ms and 69.67 → 56.48 ms at 2/4 GiB; neither layout was selected by
repeating trials until it won. This is evidence for lower *guest storage
service time* in this layout, **not** for a faster full token than
llama.cpp. The 56.48 ms storage-only result leaves virtually no room
against the historical 58.16 ms full-token wide control. Even the
parent-only GPU weight transfers in this placement (2,399,911,936 B
per token, excluding children) imply ≥76 ms at an ideal PCIe 4.0 ×16
rate. We did not time H2D or actual concurrent compute for this candidate.

### What to change next

The scalar result is not a free quality win: selecting just 1,024
individual channels per layer touched **111.992 of the 112** existing
disk bands on average (minimum 110). Using this layout would read an
average 2,321,403,344 B/token at 4 GiB, not 413 MB. Only 23.71% of
the primary's eight selected groups were also selected at the preceding
token, before charging any residual-cache space. Neither observation
justifies granting the runtime a free cache.

Do not tune another group count on this panel. Next compare **offline
channel grouping from disjoint calibration** against the original
channel order, with the same eight paid groups. Reordering the MLP
intermediate dimension must also reorder the matching down columns.
Reprice or refit all affected group scales and verify the full-coverage
endpoint before attributing a gain to routing. Count mandatory gate/up
bytes, selection, side metadata and the host/device compute split.
Do not move to publication holdouts or claim cross-family success yet.

### Replay and provenance

Other machine only: WSL2 kernel 6.6.87.2, guest ext4, physical RTX
4090 GPU 0, driver 610.88, torch 2.7.1+cu126 / Transformers 4.51.3;
same verified Mistral-7B-v0.1 packs and donor geometries as
[the calibration study](MISTRAL_W4_ACTIVATION.md). Batch-one footprint
for the storage sweeps; GPU quality is a layer-major batched reference.
Reproduction on the prepared WSL host: source under a fresh `STUDY/src`,
`bash scripts/run_channel_bands_wsl.sh PHASE ROOT STUDY`; phases in
order: score, bands, physical, storage-a..d, dispersion, bundles,
joint-op, layout-1..8, trace, history-1..8. Do not overwrite a prior
run. On either host the [sealed receipts](evidence/mistral-channel-bands.sha256)
can be audited without a GPU or model weights:

```sh
PYTHONPATH="$SRC/src:$SRC/scripts" "$PY" "$SRC/scripts/audit_channel_bands.py" \
  "$RAW" "$B1" "$W4_ACTIVATION" "$EXTERNAL" "$FFN_FLOOR" --layout --histories
```

The portable suite ran 1,612 tests per host (35 explicit Mac skips, 26
WSL skips, no failures). The CPU-only Mac native CTest ran 15 passing
cases and reported 20 platform skips. The Mac and WSL auditors agree
across all 353 scalar fields (maximum float discrepancy 2.12e−22).
No runtime defaults changed.
