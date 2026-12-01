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
