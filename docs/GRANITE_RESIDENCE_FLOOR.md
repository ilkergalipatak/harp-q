# Granite: is there room to improve fixed W6 prefix retention?

Offline diagnostic using the sealed 32-position routes, separate from the
ongoing [layout clocks](GRANITE_BMM_ADMISSION.md). No new data, GPU runs,
prompt filtering or precision changes. Register before computing the floor.

* Use all 16 measured requests, including the 16 prompt forwards and 16
  continuation forwards in each; exclude warm-ups. Reset at each request.
  Separate layers, 32 experts, 8 selected; the top two still need W8.
  Retain only complete input+output W6 expert prefixes. W8 additions are
  never cached. Do not treat these numbers as decode-only.
* First replay the fixed frequency policy. Both byte directions at both
  caps must reproduce the whole-request physical qualification, not just
  match another simulation. Then calculate the minimum possible W6 misses
  across consecutive uses of each expert. A saved miss occupies one slot
  on each boundary from the first use up to (not including) its next use.
  Discard the active interval ending last when the number exceeds capacity.
  Check this interval solver against exhaustive small cache-state search.
* For guest expert-file bytes allow ideal use of all disjoint GPU+host slots
  (3 or 6 per layer); separately, for H2D allow all GPU slots (1 or 2).
  Assume free rearrangement after each top-eight set, immediate access
  to the whole set, and future knowledge. Ignore scratch/copy cost. These
  are two **optimistic marginal bounds**, not a joint feasible policy,
  not physical-device traffic and not a bound on other packet formats.
* Report, for each budget, the current bill, floor and maximum possible
  saving vs current in each direction. Do not equate a positive gap with
  a speedup. Only consider an online cache follow-up for both budgets if
  at least 10% file and 5% H2D headroom exists at **each**; even then, an
  online policy must independently earn its own qualification and clock.

## Result: insufficient H2D headroom in the smaller GPU cache

Replaying the frozen frequency map reproduced every aggregate below for
**both physical layouts**. This denominator includes the prompt (unlike
the ABBA decode metric). Offline bounds:

| Host / engine cap | Direction | Fixed physical bytes | Optimistic minimum | Most that could be saved |
| --- | --- | ---: | ---: | ---: |
| 224 / 288 MiB | Guest file | 128,289,472,512 | 110,823,309,312 | 13.61% |
| 224 / 288 MiB | H2D | 125,516,414,976 | 120,841,666,560 | **3.72%** |
| 384 / 320 MiB | Guest file | 109,423,951,872 | 80,839,606,272 | 26.12% |
| 384 / 320 MiB | H2D | 117,906,210,816 | 107,678,760,960 | 8.67% |

The two-budget screening gate **failed**. Do not build a new replacement
policy on the premise that it can save 5% of H2D at both caps. This does
not rule out useful file-read savings, a wide-only gain, overlap, or changes
to the execution/packet layout. The two minima in a budget need not be
simultaneously achievable. No alternative policy was run on the GPU.

Reproduce with `PYTHONPATH=src:scripts python scripts/granite_residence_floor.py
CONTEXT32_ROOT`; JSON SHA-256
`d59a7488e7990dd20075fb92e73c05be86e530a02914f3e9b3e056dadc2c5a9a`.
The report pins the independent oracle, eight-scope physical qualification
and original frequency ordering and retains per-request floors.
