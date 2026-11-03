# B1 W4 baseline pilot — preparation in progress

Date: 2026-11-03. Contract: `SPEC_W4_BASELINE_PILOT.md` (approved).
**No B1 held-out quality, model-memory reduction or speedup result is available yet.**
The pilot is not complete. Do not use its synthetic correctness fixtures as quality results.

## Environment and fixed source

New Linux root: `/home/ilkergalipatak/harpq-w4-baseline.jd5fYi`.
RTX4090, driver580.178.04, torch2.7.1+cu126, transformers4.51.3, Python3.12.3;
existing read-only venv `/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv`.
No dependency/model/dataset download or native rebuild was needed. Passive hardware provenance
is `hardware.json`; `pip check` passes. Preflight had no competing GPU compute process.

Source snapshots in that root:

- `repo/` = `aba5e6d`: deterministic protocol and token freeze.
- `preparation/` = `7c38a54`: teacher collector and unchanged C1 fitter.
- `baseline/` = `eb45414`: verified dense baseline checkpoint adapter.
- `verified/` = `250883a`: full seven-projection direct-core gate and independent result checker.
- `gptq/` = upstream `2d65066eeb06a5c9ff5184d8cebdf33662c67faf`.

Upstream `gptq.py`, `quant.py` and Apache-2.0 license SHA-256s are pinned in
`src/harpq/w4_protocol.py` and checked before import. The upstream message “CUDA extension not
installed” refers to its optional3-bit extension; B1 W4 uses CUDA PyTorch operations, not a CPU
fallback. We neither install that extension nor change the original quantization math.

## Completed proof, not performance evidence

- Mac and Linux:186 CPU tests, smoke and both golden checks pass.
- CUDA: exact unquantized two-block Llama/logit replay with current masks and rotary embeddings;
  original-core versus wrapper equality; asymmetric FP32-grid RTN equality including zero groups;
  complete seven-projection visitation; rejection of unsupported/nonfinite weights.
- Unexpected model/core exceptions propagate; temporary hooks are removed even on failure.
- Teacher moments match independently captured all-token FP64 sums. The256-row diagnostic cap
  is global over the calibration sequence, not256 rows per window.
- Dense baseline safetensors replay is exact; overwritten, corrupted and missing artifacts are
  rejected. These files contain FP16 reconstructions, **not** compressed W4 deployments.
- Independent result checks reject missing/duplicate conditions, mismatched provenance, wrong
  counts/backends and inconsistent NLL/PPL. Replacing “all gates pass” with “any gate passes”
  makes the one-bad-seed test fail. Source was restored and tests ran with a fresh bytecode cache.

## Frozen data and current preparation

`protocol/tokens.npz` contains three128×512 train selections and two64×513 evaluation arrays.
Original assets and split hashes are checked against P0/C1. No held-out logits/PPL are calculated
during protocol creation, collection or fitting. Calibration block overlaps are explicitly recorded.

SHA-256:

- `protocol/protocol.json`: `1830ca4afa473049cb0701eb9256f5f80db973d7999c4c3a153721d902444ea2`
- `protocol/tokens.npz`: `8947ab08015daa5df0645c7550ccbff6a7d882842a105420d0a19459c4718f46`
- `collection-20261103/collection.json`: `eb690e1ee1fb1bb9d1397b1cafd7b4cfd13c075f63123889ee8accd7774e72aa`

Seed20261103 collection, HARP-Q v2 packs, grid RTN and GPTQ replay artifacts are **complete**.
The HARP-Q/GPTQ pair shares exactly65,536 token IDs in the same order; every one of154 projections
is accounted for. Real TinyLlama TRAIN-window unquantized replay is bit-identical before GPTQ.
All GPTQ tensor-file hashes pass. Grid/GPTQ files remain dense FP16, not physical W4 storage.

HARP-Q's physical and logical packet bytes match P0 at every matrix/prefix. The existing explicit
CUDA-ON/GCC12/SM89 q/down native oracle passes all8 prefix checks; max absolute error is
`5.364418029785156e-07`. This validates numerical compatibility, not throughput or model quality.

Seeds20261104/20261105 are now in a sequential preparation chain (collector → unchanged HARP-Q
fit → native oracle → original GPTQ). Seed20261104 is active;20261105 waits behind it. A failure
stops the chain; it does not retry with weaker precision, fewer samples or different damping.
Check logs/processes before launching another job; do not duplicate running work. The chain
performs no held-out scoring. The broader evaluator and final artifact-freeze gate are still
pending; the20-condition quality comparison has not completed or produced a B1 PPL result.

Small Mac evidence mirror: `build/w4-start-evidence.7faQHw/` (no model weights, packs or full
activations). This is a **start checkpoint**, not a completed B1 experiment archive.

## Reproduction commands

From a clean checkout containing the current scripts, on NVIDIA/Linux only:

```sh
export PYTHONPATH=src
PILOT_PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
PILOT_OLD=/home/ilkergalipatak/harpq-model-pilot.XXprIs
PILOT_C1=/home/ilkergalipatak/harpq-calibration.kDmHUl
PILOT_B1=/home/ilkergalipatak/harpq-w4-baseline.jd5fYi

"$PILOT_PY" scripts/check_w4_adapter.py --upstream "$PILOT_B1/gptq"
"$PILOT_PY" scripts/check_w4_inputs.py
"$PILOT_PY" scripts/check_w4_baseline.py
```

For a not-yet-prepared approved seed (existing output paths intentionally cause failure):

```sh
PILOT_SEED=20261104
"$PILOT_PY" -u scripts/w4_inputs.py --protocol "$PILOT_B1/protocol" \
  --old "$PILOT_OLD" --c1 "$PILOT_C1" --seed "$PILOT_SEED" \
  --output "$PILOT_B1/collection-$PILOT_SEED"
"$PILOT_PY" -u scripts/prepare_calibration.py --assets "$PILOT_OLD/assets" \
  --collection "$PILOT_B1/collection-$PILOT_SEED" --legacy-prepared "$PILOT_OLD/prepared" \
  --method diagonal --output "$PILOT_B1/harpq-$PILOT_SEED"
"$PILOT_PY" -u scripts/prepare_w4_baseline.py --protocol "$PILOT_B1/protocol" \
  --old "$PILOT_OLD" --c1 "$PILOT_C1" --upstream "$PILOT_B1/gptq" \
  --method gptq4 --seed "$PILOT_SEED" --output "$PILOT_B1/gptq4-$PILOT_SEED"
```

Grid control uses `--method grid_rtn4` and no seed. Do not rerun it into the queued/existing
`grid_rtn4` output. The GPTQ main path requires exact real-model TRAIN-logit replay before any
fitting, and all154 projections must observe65,536 tokens after true-sequential input propagation.

## Required before conclusions

1. Complete and verify all three HARP-Q/GPTQ pairs plus grid control; preserve failed runs.
2. Verify HARP-Q actual physical/logical prefix budgets and all-prefix native agreement per seed;
   freeze the complete artifact inventory before any held-out scoring.
3. Implement/test the fresh-process20-condition evaluator on32,768 targets/split. Do **not** use
   historical C1 runner output labels/settings (4096 targets) for the broader B1 protocol.
4. Apply `harpq.w4_evidence.summarize` to actual paired records and independently check file/data
   identities. Report all seeds and prefixes, including failures; no best-seed selection.
5. Archive small provenance/results, update this status and HANDOFF. No compressed VRAM, SSD/H2D
   traffic, speedup, MoE or publication-readiness claim follows from dense reconstruction quality.

MoE feasibility is discussed separately in `MOE_FEASIBILITY.md`; this run remains dense TinyLlama.
