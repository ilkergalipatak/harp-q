# Mistral development intervention: gate-only W4 scale fit

Registered before candidate packing or forward scoring. The matched-history
[external gate](MISTRAL_MC1_DECODE_HISTORY.md) did not pass. Those histories
are not tuning data. This experiment changes one projection family, not
the I/O scheduler or precision allocation.

- Re-encode all 32 gate projections from the two authenticated Mistral BF16
  shards. Keep ordinary HQRA framing, one FP16 scale per 128 values, all
  four dependent stages and every aligned stage length. Serving uses W4.
- Within each group start from encoded absmax/7. Try that scale times
  1, 0.875 and 0.75 (rounded to FP16), and one least-squares scale update
  per seed with fixed signed W4 magnitude assignments. Reassign after
  rounding. Accept only strictly lower reconstructed W4 squared error;
  keep original on ties. No input activations, tokens or label-dependent fit.
  Report BF16 reconstruction error at every prefix, not only W4.
- Unchanged: original attention and up packets, MC1 down packets and
  depths, and the live 59-of-448 up-band rule. Band identities may change.
  Compare a fresh baseline to the archived full MC1 development control
  (`1cdd430673d9b6311b6ec94261af1d8f35f370b4c3610199b5e148caa7203fc6`).
  Require exact per-target losses and selection receipts before scoring.
- Only the existing 64 × 65 development ID array (`PROMPT_DEV`), GPU 0,
  identical 64-wide teacher-forced numerical forward, 224 calls and
  5,396,496,384 aligned file bytes per arm. These are oracle read counts,
  not physical decode traffic, speed or matched-cap evidence.
- Primary: candidate minus control mean target NLL on columns 17–64,
  one-sided paired whole-window bootstrap upper 95th percentile strictly
  below zero (PCG64 seed 620476, 10,000 resamples of 64 windows with
  replacement). Also require nonpositive mean change on all 64 positions.
  Report first 16 separately. No grid using these outcomes, no claim of
  independent publication quality, no change to release defaults.

Secondary, descriptive only: reuse the already scored full-GPU llama.cpp
Q4_K_M on these **same development IDs**. Verify both 32-window raw files
against their sealed reports and derive the shifted per-target losses. Show
both HARP arms against this control on prompt, suffix and full context;
do not substitute it for the registered primary or label it held-out.
The panel is `qlayer.cxf0UF/micro-panels/dev.npy`, **not** the identically
named file in `panels/`. Only the registered SHA is accepted.

## Development result (Windows / WSL2, RTX 4090 GPU 0)

Both forwards completed under separate 4 GiB/no-swap host scopes. The
fresh control reproduced all 4,096 historical target losses and band
selections. All 32 calibrated gate matrices were actually used at W4:
998,244,352 gate bytes within the unchanged 5,396,496,384-byte oracle
bill. The choice tape changed in all 32 layers, not necessarily at every
position. Primary and secondary records replayed on Mac; a separate
bootstrap using resampling multiplicities reproduced the upper bound.

| Relative perplexity (lower is better) | First 16 | Last 48 | Last 48 upper 95% | Full 64 |
|---|---:|---:|---:|---:|
| Calibrated vs original MC1 | −0.172% | −0.669% | −0.223% | −0.545% |
| Original MC1 vs development Q4_K_M | −3.906% | +1.492% | +2.305% | +0.115% |
| Calibrated vs development Q4_K_M | −4.071% | +0.813% | +1.652% | −0.431% |

41/64 windows improved on the suffix. The registered improvement over
MC1 passed; the suffix upper bound **against Q4_K_M still exceeds +1%**.
These are dense teacher-forced positions on a development panel, not
incremental KV decode or an independent external victory.

Of 1,879,048,192 gate weights, 14,666,823 of 14,680,064 group scales
changed. SSE ratios versus original W2/W4/W6/W8 were respectively
0.8608 / 0.8289 / 1.3935 / 2.7342. Fitting W4 made the higher
prefixes worse against BF16: do **not** deploy this scale table as
a universal replacement. Keep this artifact gate-only at W4.

Artifacts: `deployment32-v1/gate-scale-v1` on WSL; only small receipts
and source belong in Git. See the [evidence ledger](evidence/mistral-gate-scale.sha256).

## Physical operator follow-up (fixed before execution)

Use this exact sealed gate pack, the existing ordinary HQRA fused CUDA
kernel, ext4 O_DIRECT and one reusable pinned/device staging pair. Read
W4 for every gate, layer order 0..31, with a seeded normal, a zero,
an endpoint impulse and a second normal input. Also test W2/W6/W8 for
layers 0 and 31; request W8 with stage 1 missing but later files present
for both. Compare every output with the stripe-wise FP64 reference:
allclose rtol 2e-5, atol 3e-5; nonzero row norm relative error ≤1e-5.
Reconcile every file/H2D byte and require W2 fallback without later reads.
This is an operator qualification, not a full-model history or a clock.

**Result: passed on GPU 0.** The existing fused kernel matched all
2,293,760 output scalars across 40 requests. Worst absolute error
3.43e−7; worst nonzero-row relative L2 error 1.29e−7 (rounded upward).
The 32 W4 requests read 998,244,352 framed file bytes and copied
968,884,224 payload bytes H2D. Each missing-stage request attempted
only stages 0 and 1; the returned base-only output had the same SHA
as its explicit W2 request. Stages 2 and 3 existed in those views.
Mac independently checked the WSL ledger, per-request byte geometry,
fallback/output hashes and the numerical acceptance summary, not CUDA
execution. No resident-cache hit rate or elapsed time was measured.

### Reproduction and next decision

Use the pinned builder/scorer sources and manifests in the ledger.
`build_mistral_gate_scale.py` writes to a new pack folder;
`run_mistral_gate_scale_wsl.sh` runs the two numerical GPU arms.
`audit_mistral_gate_scale.py q4` derives portable targets from the
two previously recorded Q4 raw files. Its `audit` command needs the
score folder, the pinned archived control, Q4 report directory and
portable Q4 targets. `qualify_mistral_gate_scale.py PACK HOLE LIB CRC`
runs in a 4 GiB/no-swap scope; HOLE is a read-only view of the pack
containing exactly gate layers 0 and 31, stages 0/2/3 for each.
The raw physical record is `gate-scale-v1/physical/raw.json`.
Last regression: 1,450 Python tests per OS, 35 explicit skips on Mac
and 26 on WSL. Mac CPU CTest: 15 passed, 20 platform skips.

Next: replace only these 32 W4 gates in the complete physical MC1
reader with manifest-bound precedence, then replay original vs calibrated
on the same predeclared development histories with GPU-resident KV. Require
identical cache budgets, requested precision, per-token file/H2D billing
(record extent counts separately), and an independent incremental reference.
Do not treat the disclosed external histories as fresh confirmation.
