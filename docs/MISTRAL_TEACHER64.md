# Can the physical packet worker reproduce a scored 64-position history?

Registered before launching GPU workers. WSL2 GPU 0 only; no new data,
weights, placement tuning or clock. Use row zero in the original order
of each 512-window confirmation panel (WikiText and Shakespeare),
regardless of its loss. Reuse sealed model, map, 59 eight-page bands per
layer, offline sandbox and eight-thread host worker. Give the worker
only the first 64 IDs, never the final shifted target, other rows or prior
scores. This is teacher forcing: consume the fixed next input even at EOS;
do not claim free generation or 128 independent texts.

Run a separate dense quantized causal forward without KV on each row at
4 GiB host RAM. Then run the physical worker sequentially: WikiText 2 GiB,
Shakespeare 4 GiB, WikiText 4 GiB, Shakespeare 2 GiB; zero swap throughout.
Carry actual GPU KV from the 16-position layerwise prefill through 48
single-position steps. Compare *all* FP32 logits and selected page sets,
not just top-1. Keep the established physical-vs-dense tolerance (max
absolute logit error ≤0.003, max relative row norm ≤0.0001, zero changed
greedy IDs and zero changed page sets; within-set ordering is descriptive).
Require bit-identical scores and selections across host budgets. For the
link to the scored 64-window-batch ref, require both dense and physical
64-target mean NLL within 0.0001 nat/token of that row's archived HARP loss.
Verify packet traffic, actual input histories, scopes, no OOM, quota,
and prefill and continuation separately. Preserve a failed numerical
gate even if the NLL gate passes. No inference about whole-client VRAM,
NAND or latency against llama.cpp from this check.

### Reproduction

Start with a new private study directory on the profiled WSL host;
put worker checkout `0465f80` in `STUDY/src` and copy the authenticated
`rows.sha` and `leaf-queue.so` from `micro-layer-v1`. Use the existing
offline model interpreter and libraries, exact GPU 0 UUID, eight OMP/MKL
threads, one OpenBLAS thread and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
From that checkout with `PYTHONPATH=src:scripts` and absolute paths:

```bash
set -euo pipefail
"$PYTHON" scripts/launch_qcompact.py teacher64 "$ROOT" "$STUDY" "$SWAP" \
  "$LANG_STUDY" "$ANCHOR/packs" "$SHARED" "$CRC_LIB" "$FUSED_LIB" \
  --quality-panels "$WIKI/panels/ids.npy" "$WIKI/second-source-score-v1/panels/ids.npy"
(cd "$STUDY"; set -C; sha256sum g*/{result,scope-start,scope-end}.json > receipts.sha256)
pin=$(sha256sum "$STUDY/receipts.sha256" | cut -d' ' -f1)
# From auditor checkout 5977a0e:
"$PYTHON" scripts/audit_micro_teacher.py "$STUDY" "$pin" "$WIKI" "$WIKI/micro-layer-v1"
```

A failing scope remains in its directory. The model processes do not mount
the supervisor's panels or reference outputs. Replaying this functional
check requires the six score/selection archives and receipts, authenticated
reference metadata and IDs, but not the weights or a GPU. The `passed`
field is the numerical decision; a successful auditor exit alone is not.

**Follow-up registered after the first WikiText physical arm:** a changed
page set appeared already at position 8. To distinguish reference length
from deployment differences in prefill, run two fresh dense workers on
the *same first 16* inputs rather than 64, changing neither method nor
threshold. After all six primary jobs close, use a new study and the
same launch command with `--oracle-prefix-only`. Compare dense16 vs
dense64[:16] and each physical prefill vs both. This diagnoses only the
first 16 positions, not continuation or the cause of every changed page.
It cannot overturn a failed primary gate.

### Result: identical across RAM budgets, not always equivalent to dense inference

All six primary processes completed on the WSL2/ext4 RTX 4090 (GPU 0,
driver 610.88). No OOM or swap. Storage and GPU counts below are logical
file reads and H2D payload, not physical NAND counters. Each complete
64-position model output and ranked selection array was bit-identical
across host budgets; the 128 unique top-1 predictions across the two
windows all matched dense64. Scoring the shifted targets gave:

| Source | Archived HARP NLL | Physical NLL, both caps | Physical minus archived (nat/token) | Max absolute / relative logit error vs dense64 | Differing selected sets out of 2,048 | Primary verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| WikiText | 2.17058963 | 2.17060127 | +0.00001164 | 0.0303683 / 0.00159228 | 11 | Fail |
| Shakespeare | 3.57895584 | 3.57895541 | −0.00000043 | 0.00007534 / 0.00000295 | 0 | Pass |

Both NLL differences satisfied 0.0001. WikiText nevertheless failed
the score and set criteria. In zero-based (position, layer) coordinates,
the first difference was (8, 3). Seven differing sets were in prefill,
four in continuation; each substituted eight of the 472 selected pages.
Those 88 substitutions are summed over position-layer sets, not 88
unique physical pages. Rankings differed at 190 sets on WikiText and
one on Shakespeare; order within an unchanged set is not a selection loss.

| Memory budget | Prefill file / H2D bytes | 48 continuation steps file / H2D bytes, per window |
| --- | ---: | ---: |
| 2 GiB host, no swap | 5,902,041,088 / 5,788,270,592 | 166,812,057,600 / 182,578,446,336 |
| 4 GiB host, no swap | 5,902,041,088 / 5,788,270,592 | 81,462,165,504 / 182,578,446,336 |

The larger host cache removed ~51.2% of continuation file bytes without
changing H2D bytes or outputs. Maximum observed physical-worker cgroup
peaks were 2,056,654,848 and 3,772,858,368 B; Torch reserved peak
1,742,733,312 B throughout (not whole-client VRAM).

**Dense prefix intervention** (source `f5f1d45`). Vary solely the dense
reference input length; compare the same first 16 causal positions.

| Source | Dense16 vs dense64[:16]: changed sets | Physical prefill vs dense16 | Physical prefill vs dense64[:16] |
| --- | ---: | ---: | ---: |
| WikiText | 7 | 0 | 7 |
| Shakespeare | 4 | 4 | 0 |

Physical-vs-dense16 maximum absolute errors: 0.00003862 / 0.0315270
respectively. No top-1 changes in these prefix comparisons. Even the
dense reference changes selected sets with execution shape. Shortening
it removes the WikiText prefill discrepancy, but introduces one on
Shakespeare. This does not isolate a specific CUDA operation, prove
future-token leakage, or explain the four WikiText continuation differences.
Keep the primary gate closed. Next diagnostic: capture the 59th/60th
band scores and both selectors' inputs at the first disagreement, on the
unchanged rows, before considering any change to the quality-tested policy.

WSL archives `qconfirm.935ocF/teacher64-v1` and
`qconfirm.935ocF/teacher64-prefix-v1`. See the [receipt and report
hashes](evidence/mistral-teacher64.sha256). For the prefix intervention,
replay `scripts/audit_micro_teacher_prefix.py PREFIX PREFIX_PIN PRIMARY PRIMARY_PIN WIKI`.
Independent Mac reconstruction from the eight score/selection archives and
scope receipts reproduced **both** WSL report hashes byte-for-byte. Linux:
1,101 Python tests passed, no skips. No model weights or raw text in Git.

### How to diagnose a changed page without changing the selector

This is a retrospective mechanism check, not a fresh sample for estimating
failure frequency. Use zero-based (position, layer): WikiText (8, 3), its
first changed prefill set; WikiText (19, 8), its first changed decode set;
and Shakespeare (8, 13), its first dense16/dense64 disagreement. These sites
were frozen in worker `e510459` before collecting their gate values.
Run the teacher64 launch command above in fresh studies: first
`selector-prefix-v1` with `--selector-witness --oracle-prefix-only`,
then `selector-full-v1` with `--selector-witness`. This yields four dense
workers and two physical 2 GiB workers. The previous study already verified
the two physical host budgets yield identical scores and ranked pages.

At each site record the actual post-SiLU FP32 gate vector in original channel
order, channel permutation, 448 FP64 band energies and 59 ranked band IDs
**after** the production decision. No data is fed back into inference.
Bind each rerun's entire score/choice archive to the uninstrumented worker
by SHA-256; verify the captured bands map to that position's actual 472
ranked pages. A different archive is an invalid diagnostic run, not a change
to the reference. Ignore all instrumented timings.

Use auditor `b41eea3`, with exact GPU UUID and the existing offline
environment. The first command also verifies that the physical, dense16 and
dense64 expressions choose the same or different bands **on each identical
gate vector**; the other rows in a dense reduction are replicas because the
reduction is strictly within 32 channels. The second command can independently
reconstruct the CPU portion on a machine with the authenticated prior score
files and new receipts/witnesses, without copying weights.

```bash
"$PYTHON" scripts/audit_micro_selector.py "$WIKI" "$PREFIX_PIN" "$FULL_PIN" --cross-on-gpu
"$PYTHON" scripts/audit_micro_selector.py "$WIKI" "$PREFIX_PIN" "$FULL_PIN" --use-prior-scores
```

**Result (WSL2, RTX 4090 GPU 0):** all six scopes finished with zero swap
and no OOM. Each full logit and ranked-page archive had exactly the same
SHA-256 as its uninstrumented counterpart. The table shows the *last
admitted band*, ranked 59 of 448; the runner-up was rank 60. Each band
contains eight 4 KiB pages. The gap is the 59th minus 60th energy in the
**dense64** forward; it is not the difference between two paths' outputs.

| Frozen site (position, layer) | Dense16 | Dense64 | Physical | Dense64 energy gap | RMS gate difference, dense64 vs physical |
| --- | ---: | ---: | ---: | ---: | ---: |
| WikiText prefill (8, 3) | 324 | 232 | 324 | 1.20835e−7 | 8.86448e−8 |
| WikiText decode (19, 8) | — | 15 | 13 | 3.43357e−7 | 2.73246e−6 |
| Shakespeare prefill (8, 13) | 79 | 16 | 16 | 5.64927e−7 | 1.80861e−7 |

Eight observed gate vectors × three GPU replays = **24/24**: all 448 FP64
band energies were bit-identical to that vector's production values and
all 59 band IDs matched **in order**. An independent NumPy FP64 reduction
reproduced the ordered choices for all eight. None had an exact tie at the
cutoff. Where paths disagreed, the *inputs to the selector* already differed
enough to swap its last band; sorting backend, per-band reduction shape and
tie-breaking did not cause those exchanges. The Shakespeare dense64 and
physical inputs also differed, but stayed on the same side of the boundary.

This locates the immediate mechanism, not the first upstream CUDA operation
to introduce a difference. Decode position 19 follows earlier divergent
decisions and different KV execution shapes. Three retrospectively chosen
sites do not estimate a population rate or explain all 11 WikiText changes.
The original strict parity failure stands. Next isolate the *consequence*:
in a diagnostic-only branch, replay the same frozen page IDs in dense and
physical execution, still reading only those pages; compare every logit to
the original dense reference and to autonomous physical selection. Do not
use this oracle-aided control for quality, latency, or deployment claims.

[Ledger, crossed replay and portable report pins](evidence/mistral-teacher64.sha256).
Mac replay using the already-pinned score files reproduced the portable WSL
report byte-for-byte. Linux: 1,105 Python tests passed without skips.
