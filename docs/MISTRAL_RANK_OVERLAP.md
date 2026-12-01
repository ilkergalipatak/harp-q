# Early rank handoff on the actual current down activation

The [host decomposition](MISTRAL_PROJECTION_CLOCK.md) localized the
dominant gap to down projections in both orders. Can independent work
actually overlap? Start the unchanged stable FP64 energy rank on the
current activation and enqueue a 112×int64 D2H into an owned pinned slot;
record a stream event **before** entering the unchanged lower-prefix
acquisition. Join that ticket before issuing any upper read. No
prediction of future routes, next-token input, unsigned data or reuse
of another layer's result. Exactly 896 extra host bytes of named pinned
storage plus one event, unchanged GPU and no-swap cgroup caps. No
new shard, panel or adaptive tuning. This is a separate experimental
worker; the reference reader and default serving order stay unchanged.

Before timing: run three balanced orders Q/E/F, E/F/Q, F/Q/E on WSL
GPU 0; Q = original depth-64 queue, E = same queue with early pinned
rank handoff, F = full upper. Match the prior 16-token qlang prompt,
two width-one warmups and six width-one measured positions. Unfenced
whole-forward time ends at host logits; no diagnostic projection clock.
Validate all scores, up/down routes, tiers, prefix bytes and SQE/CQE
traces against pinned controls. Check one actual rank ticket per
selected layer and width-one position; report how many were already
ready on return from acquisition. Do not infer saved wall time from
the amount overlapped. Record all block means and p95. Require E to
beat Q by at least 5% on **both** metrics in **each** order before
keeping a serving change. Report comparison to F separately. Small
repeated-position internal check only; no production percentile or
external performance claim.

## Result: confirmed internal advance, no win over full upper mean

Nine new separate WSL2/ext4 RTX 4090 GPU 0 processes, driver 610.88,
Mistral-7B-v0.1 batch one, same-boot, 2 GiB host/no swap, 1,728 MiB
CUDA allocator cap. All 6,912,000 logit scalars and every route and
warm file/H2D bill matched their pinned same-arm controls byte for byte.

| Order | Stock queue mean / p95, ms | Early mean / p95, ms | Full upper mean / p95, ms | Early vs stock mean / p95 |
|---|---:|---:|---:|---:|
| Q E F | 2507.3 / 2714.9 | 2106.4 / 2143.1 | 2070.3 / 2105.4 | −15.99% / −21.06% |
| E F Q | 2439.1 / 2691.3 | 2094.6 / 2121.7 | 2092.1 / 2161.8 | −14.13% / −21.17% |
| F Q E | 2445.7 / 2695.4 | 2117.3 / 2159.1 | 2100.3 / 2181.9 | −13.43% / −19.90% |

The registered 5% internal gate passed in all three orders. As a
descriptive check, E was faster than Q at all 18 matched positions
(6.45–23.26%); it was faster than F at only 5/18. These are six
repeated inputs, not 18 independent prompts. Early was
still **slower than full upper in mean** by 1.74%, 0.12%, 0.81%;
p95 was mixed (+1.79%, −1.85%, −1.05%). This does not establish
equivalence or superiority to full upper, an external engine, or on
new text. Q and E each consumed 3,737,067,520 guest-file bytes and
4,047,249,408 weight/embedding H2D bytes per warm token: 6.00% and
5.48% less than full upper. Both return 112 rank IDs per down layer
to the host; those control IDs are not weight H2D. No media-level
NVMe counter, global VRAM reduction or startup-speed claim.

The rank event was already ready on return from base acquisition for
576/576 measured down calls. The observed post-acquisition join plus
host list conversion took 0.66–0.70 ms per token summed over 32 layers.
This demonstrates readiness, not that the entire 376–384 ms acquisition
window was saved by arithmetic. The intervention changes the placement
and handoff of ranking as a unit. Peak CUDA reserved memory was
1,709,178,880 bytes in every arm; E peak cgroup usage was 2,015,764,480
to 2,030,419,968 bytes. Mac replay produced the byte-identical WSL report.
WSL `projection-clock-v1/rank-handoff-v1`.
[Source, scope and output seals](evidence/mistral-rank-handoff.sha256).

### Next resource envelope (prediction, not a timing)

Repricing the same six measured positions from block 1: with a 4 GiB
host scope, using the existing larger RAM pool but the same GPU pool and
allocator cap, the forecast warm (guest-file, weight H2D) bytes/token are
(1,957,568,512, 4,047,249,408) for E and (2,196,250,624, 4,281,999,360)
for F. Use `depth(...,full=...)`, `choose_slots` and `expected_step` on
the pinned original manifest at each `admission_limits` pair, reserving
8 MiB from each pool as in the worker. The 2 GiB calculation matches all
224 actual base charges per arm in aggregate, and all tight slot identities.
Then add each actual embedding row, up-queue receipt and down bill.
The number of RAM-resident matrices goes from 31 to 73, GPU stays at 99.
Same absolute data advantage, different time available to hide ranking.
Admission, real bytes, speed and quality must still be demonstrated at
that budget; this is **not** a second GPU budget or a second hardware test.

### Reproduction

Use the pinned `17008b7` serving source and a **second, disposable copy**
for E. Never patch the active serving tree. Check its worker hash, apply
`git apply --unidiff-zero scripts/studies/mistral-rank-overlap.patch`
in the copy and verify the new worker hash before running anything:

| Worker | SHA-256 of `scripts/fallback_history_device.py` |
|---|---|
| Q and F | `8d13a94edd536ecc6173a60a9716ff08da56f908b7af6ea2c969650184d17c4e` |
| E | `50a932ba82a1e79e4a53a4d0639341bd041d456268fed9890b9dff7f0bac2bb1` |

Keep each scope's source imports local to that tree. In the registered
order above, create a fresh `bN/queue|early|full` directory and invoke
the same launcher with canonical absolute inputs (no projection clock):

```sh
PYTHONPATH="$SRC/src:$SRC/scripts" "$PY" "$SRC/scripts/run_fallback_history_wsl.py" \
  "$ARM_DIR" "$ROOT" "$ORIGINAL" "$MC1" "$SHARED" "$MAPS" "$PROBE" "$GROUP" \
  "$ROW_INDEX" "$UP_QUEUE" "$CRC" "$BASE_KERNEL" "$DOWN_KERNEL" "$LEAVES" \
  "$TABLE" "$QLANG_FIT" --arms "$MODE" --down-ring "$DOWN_RING"
```

Q and E use `decode-queue` and the qualified compact fallback CUDA op;
F uses `decode-full` and the full-MC1 CUDA op. The parent launcher
sets up the read-only per-arm file visibility and private memory budget.
Do not pass the external Q4 scores, prior results, oracle route tape or
published-document panel to a worker. Replay the complete crossover via
`scripts/audit_rank_overlap_clock.py OLD_DECODE_QUEUE_ROOT STUDY_ROOT
NINE_RESULT_SHAS` with chronological hashes.

### Integration fidelity check

On a crossover pass, expose `--early-down-rank` as an **opt-in** for
the queue and the two development arms, not for full/serial or for the
diagnostic projection clock. Preselect three independent process
checks: qlang fit row 0 in `decode-queue`, development row 0 in
`dev-ordinary`, development row 32 in `dev-learned`. This exercises
the unchanged prompt, both W4 parent tables, two lengths and the actual
integrated command. Require bit-identical logits, ordered ranks, routes
and identical per-position file/H2D bills vs each archived ordinary-order
worker; check every upper CQE and ticket, no host OOM and the existing
device cap. The two development sessions qualify long-history behavior,
**not** speed on new text: no matched long-history clocks in this test.

Integration check completed on WSL GPU 0, source `afe1974`. The archived
reference and integrated flag agreed bitwise on all 4,864,000 logits,
up/down ranks, live-history inputs and packet bills; 188,081 completed
selected body ranges and 3,328 current-activation tickets verified.
All 3,328 tickets were ready when acquisition returned. Mac replay of all
raw arrays and receipts reproduced the WSL report byte-for-byte. No
new language, equivalence or speed conclusion on these two long rows.

The first attempted fit worker stopped **before any GPU forward**:
Windows `nvidia-smi.exe` failed when inheriting the 237-character WSL
working directory, but the same query succeeded from the 229-character
directory and from `/`, both outside and inside the isolated scope.
Only the telemetry child cwd changed (`8200d4c`); both idle samples and
CUDA UUID attestation were still mandatory. Failed log retained under
`integrated-v1/fit`; completed evidence is under
`integrated-v1/qualified`. No timings were retried or discarded from
the nine-run speed trial. To replay, run `scripts/audit_integrated_down_rank.py
OLD_DECODE_QUEUE_ROOT STREAM_TRANSFER_ROOT QUALIFIED_ROOT THREE_RESULT_SHAS`
in fit, row-0, row-32 order. [Hashes](evidence/mistral-rank-handoff.sha256).
