# One-group direct-read lookahead in the full Mistral graph

Registered before running any lookahead GPU cell. The [RAM placement
study](MISTRAL_RAM_EXCHANGE.md) leaves all 29 common host extents intact.
Only the time of the next **mandatory coupled** read may change. No next
token, layer, terminal, KV or unselected expert prefetch; no downloads.

* Use the original physical GPU 0 fixture, full hybrid Mistral, 16+8
  teacher-forced histories 40–47, warm row 4 per cell, batch one. Same
  deterministic weights, two-thread crypto, cgroup 1,472/1,536 MiB,
  no swap, allocator and 100-ms sampled board bound 2,560 MiB.
* Two alternating 3,735,552 B page-aligned base+middle slots, populated
  on first touch before inference in both staged arms. One I/O worker
  in both. Serial submits and waits at demand. Ahead submits at most
  one subsequent group, inside the same 14-group layer. A short or
  failed read must abort; use only after exact extent completion and
  existing CRC/SHA/parent checks. Never carry work over a layer,
  budget switch or request boundary. Do not persist new cache entries.
* Before clocks, require separate guarded physical witnesses for both
  staged arms on rows 40–41: all effective fd/offset/length multisets
  equal the sealed incumbent; actual H2D equal at each of 18 forwards;
  full score and KV identities, IO, caps and worker drain checks pass.
  Observe actual direct-read intervals against device activities and
  foreground verification separately; do not count CPU futures as GPU
  overlap. Guarded timings are diagnostic, not serving measurements.
* Then compare uninstrumented incumbent (I), staged serial (S), ahead
  (A) in four independent three-process blocks: I/S/A, A/S/I, S/A/I,
  I/A/S. No concurrent benchmarks. Against **each** of S and I,
  require >5% shorter median sum of nine forwards, ≥6/8 paired wins,
  non-worse pooled decode p95, and all correctness/resource gates.
  Record a serial-staging penalty rather than crediting it to lookahead.
  If both pass, run fresh native Q4_K_M controls on the same eight rows
  with identical caps, 14/33 GPU layers and eight threads. Match native
  scores to the pinned previous native raw files. Apply the same timing
  gate; a historical baseline alone is not an external speed claim.
  No new language-quality or cross-family gate on these calibration rows.

If opened, the external comparison runs **new ahead processes too**.
Interleave N40/N41/A0, A1/N42/N43, N44/N45/A2, A3/N46/N47, with
each native process cold-checking its own private GGUF. Never pool this
replicate with the internal clocks. Align only the native 16-token
prefill and first eight decode calls; label clock-boundary differences.

Secondary diagnostic (not a promotion gate): in the already recorded
two-row witnesses, measure the time in base, middle and terminal packet
proofs when **neither** a coupled read nor a GPU activity is observed.
Use interval unions; do not subtract two overlapping totals or infer a
speedup from this accounting. Common projection checks are not traced
by this witness.

## Execution and replay

Use the sealed [equal-byte RAM experiment](MISTRAL_RAM_EXCHANGE.md) on
WSL2/ext4 and the original physical GPU UUID mask. `FR` is the fresh
eight-history replication; `EX` is its RAM-exchange child and `PRG` is
the guarded address-audit directory under `EX`. Preserve the original
`GQ`, `C`, `P`, `TWIN`, `RC`, `SP`, `I`, `ROOTR`, `EXLIB` and private
interpreter/import tree. Use a new private `LA` directory and put
`LA:PRG` (expanded paths) first on that tree. Stage `group_lookahead.py`
from `src/harpq/`, and the named run, launch, audit, fault, diagnostic
and external scripts from `scripts/` directly there. The run retains
the validated common RAM placement, GPU-resident activations and live
KV; it does not download or materialize a new model.

From `LA`, with all paths exported:

```sh
bash launch_group_lookahead.sh witness
(set -C; "$py" witness_group_failure.py > faults.json)
bash launch_group_lookahead.sh clock
# Only if the registered internal comparisons both pass:
"$py" -u external_group_lookahead.py launch
```

Use new directories for fresh measurements. To **audit** existing runs
without launching the model, check `execution.sha256`, replay
`audit_group_lookahead.py witness` and `audit_group_lookahead.py clock`
against `witness.json` and `report.json` with `cmp`. Likewise replay
`witness_group_failure.py` against `faults.json` (real direct IO, no
model inference) and, if present, `external_group_lookahead.py audit`
against `external/report.json`. Keep full scores, packs, event traces
and scope logs private on the test host.
