# Price of restoring Mistral Q4 precision (calibration only)

Freeze this protocol before computing any ladder scores. Use only the
64 training-source A histories (`CAL_INPUT`, SHA-256 prefix `420142e0`),
not the 256-window confirmation, C/E or the publication reserve. Keep the
paired HQRPAIR1 bank, conditional centers and the previous 1,904-child
stride mask unchanged. For each layer list its unpaid stripes in ascending
address order. Interleave rank rounds across layers in the order
`(5*j) mod 32` for j=0..31. In round t buy unpaid index
`(17*t) mod initial_unpaid_count` for that layer if t is less than the
initial count. The counts (52/53) are coprime to 17. Stop at cumulative
counts 1,904 / 2,464 / 3,024 / 3,584. No purchases are revoked.

Run actual selective packet reads and compare the same 47 observed targets
at positions 16–62 in each history with the native llama.cpp Q4_K_M.
Require each layer's exact offset list and byte count, independent source
identities, and all-child compact score parity with unsplit same-backend
Q4. Report all four PPLs, the relative PPL against external, the two
contiguous half effects and a one-sided paired whole-window bootstrap
upper (10,000 resamples, seed 620735, same draws across arms). Passing the
descriptive calibration screen requires both halves and upper ≤+1%.
No interpolation, assumption of monotonic loss, or replacement of the
original 1,673,914,919 B cap. This is not fresh confirmation or timing.

### Storage control, fixed before reviewing the language decision

Replay each arm and an unmodified native GGUF with guest `O_DIRECT` on
the existing files. Scan exactly the required unique 4 KiB pages in
physical-offset order per file; coalesce contiguous requests and deduplicate
boundary pages for static. Give every arm the same real, preloaded 256 or
512 MiB of stored pages, in deterministic request order. Hash the entire
delivered page stream (cache plus misses) against a no-cache read. Report
prefill separately, never as free cold saving. Measure syscall bytes and
process `read_bytes` deltas, not NAND traffic, model latency, or full process
RAM/VRAM parity. This isolates gate/up storage only; metadata is accounted
separately. For context also report the *unmeasured* matched lossless-static
page price from the earlier [transport study](MISTRAL_RECOVERABLE_TRANSPORT_PRICE.md).

### A result and next decision fixed before drawing new histories

| Children bought | Optional MiB | PPL (A) | vs native | One-sided upper | First / second half |
|---:|---:|---:|---:|---:|---:|
| 1,904 | 476 | 12.16844 | +3.102% | +4.769% | +3.746% / +2.462% |
| 2,464 | 616 | 11.93967 | +1.164% | +2.400% | +0.788% / +1.540% |
| 3,024 | 756 | 11.76488 | −0.317% | +0.562% | −0.976% / +0.346% |
| 3,584 | 896 | 11.78167 | −0.175% | −0.049% | −0.208% / −0.143% |

Native llama.cpp PPL **11.80235** on these 3,008 observed targets. Full
packed and same-backend unsplit score archives have identical SHA-256.
Do not assume higher precision monotonically lowers finite-panel NLL.
The first tested qualifying non-full point is 3,024, **280 MiB more**
than the old 1,904-child placement. This does not meet the original price.

Confirm only that point, retaining its exact mask and centers. Select
256 new training-source histories, seed 620736, excluding all historical
spans from the 620733 draw **and** its 256 selected windows; verify their
original input hashes/offsets, without reading their language scores.
Keep the same gap/12-gram exclusion, 4 interleaved batches, 47 observed
suffix targets, external llama.cpp Q4 and all four read receipts. Reorder
to corpus-stratum order for halves and paired resampling, seed 620737,
10,000 draws. Require both 128-history halves and the one-sided upper
≤+1%. No test of other ladder rungs on these histories, no reroll, no
held-out test-set or latency claim. A pass only admits this *higher*
budget to matched end-to-end testing; a miss closes this placement.

## Independent outcome: close this placement

After excluding **1,873 intervals**, all 256 new windows were evaluated
in four independent HARP passes and four matching native passes on physical
WSL RTX 4090 GPU 0. There were 12,032 observed next-token targets. Packed
PPL **12.13753**, native **12.04804**: **+0.743%**, halves **+0.862% and
+0.624%**, one-sided upper **+1.173%**. The point and halves are within
1%, but the prespecified upper is not. **Noninferiority was not established**;
the data do not establish a loss greater than 1% either. No additional
histories to rescue this policy. No inference about BF16 equivalence.

In each HARP pass all 32 ordered extent lists were exact; parent payload
1,174,405,120 B, child payload 792,723,456 B (560 children omitted).
Total 1,967,128,576 B plus 374,795 B for one catalog/manifest/centers/mask.
The 227 non-gate/up tensor records matched the verified unsplit graph.
For all 256 external window means the maximum discrepancy between the
compact and independently recomputed raw-logit loss was zero. The jobs
were untimed layer-major teacher forcing (64 × 64, TF32 off, PyTorch
2.7.1+cu126, host driver 610.88; separate 4 GiB/no-swap scoring scopes).
This is not batch-1 serving or actual per-token traffic.

### Real equal-cache storage control

The 4 GiB/no-swap replay on WSL ext4 reached a 574,836,736 B host peak.
All 15 cold/warm cases completed. At each nonzero cache size the preload
really read that many guest bytes before serving. Warm plus missed pages
hashed identically to each arm's own cold stream. All counts below are
**guest direct-read bytes for gate/up per panel pass**, excluding preload
and metadata. The HARP full layout occupies 2,113,929,216 payload bytes.
The native GGUF tensor ranges share the file with other tensors and are
not page aligned. Its last physical page contains only 2,240 B; the guest
charged 4,096 B, but preadv returned only 2,240. We verified EOF and did
not treat the 1,856 B difference as file data.

| Warmed page cache | 3,024-child HARP | Native static Q4 | Guest reduction |
|---|---:|---:|---:|
| None | 1,967,128,576 | 2,114,191,360 | 6.96% |
| 256 MiB | 1,698,693,120 | 1,845,755,904 | 7.97% |
| 512 MiB | 1,430,257,664 | 1,577,320,448 | 9.32% |

Against the previously measured *encoded* static payload and an ideal
equal cache, the corresponding arithmetic differences would be 5.61%,
6.44% and 7.56%; not direct measurements for a compressed runner. The
equal-cache advantage over native is real for this component; the joint
quality gate still failed. No warm-up, decode latency, NAND, full-model
memory or promotion claim. A separate [equal-price request-oracle
diagnostic](MISTRAL_EQUAL_PRICE_PHASE_ORACLE.md) uses only A.

### Reproduction

Private WSL experiment: `mistral-refinement-regret-v1/recover-q4.Aro0hB/budget-ladder.IbkGXd`.
[Hash ledger](evidence/mistral-recoverable-ladder.sha256); no private
logits, corpus, archives or weights transferred. The initial external
launch in `external/` failed before inference because the existing
llama.cpp library directory was absent from the loader path. The successful
`q4-native/` and all new native runs use the pinned toolchain, its binary
directory on `LD_LIBRARY_PATH`, a successful `ldd` check, and actual 33/33
GPU placement. GPU identity, host scopes, read lists and score artifacts
are verified independently. The first direct-reader attempt rejected
the EOF tail; the measured run explicitly distinguishes file bytes and
charged pages. Neither correction changed inputs, masks, or acceptance.

- `python scripts/run_recoverable_ladder.py plans NEW_PLAN_DIR`; the score command
  takes the original bank, selected frozen count, single input and fresh
  output directory. Create the isolated scope and read-only mounts first.
  The CLI takes the GPU lock; do not nest it under a second nonblocking lock.
- For the second panel use `python scripts/freeze_recoverable_confirmation.py STUDY_ROOT LAYER_VALUE --after PRIOR_CONFIRMATION --out NEW_HOLDOUT`.
  Select only count 3,024 with this panel. The native reference uses
  `learned_gate_external.run` with each input's registered digest.
- `python scripts/replay_recoverable_ladder_io.py BANK PLAN_DIR GGUF NEW_JSON`
  measures the page control. `python scripts/audit_recoverable_ladder.py LADDER A_INPUTS GGUF_CONTROL_DIR`
  recomputes both quality decisions and checks the sealed direct-I/O bills.
  Run with `PYTHONPATH=src` on a host holding the original artifacts.
