# Can already-resident optional packets close the Mistral quality gap?

Preregistered before scoring. Fixed V4 (20 up W4, 60 down W4, first
12 down W6), 1,791 A-selected RAM leaves, cold window. Allow at most
four additional up1, four down1, and four down2 leaves per layer and
position. Take these in the **current** router order, only when already
validated in RAM from an earlier paid request in this window. A down2
bonus must have its down1 in the current computation. No speculative
prefetch, transfer from another request, or change to guaranteed/base
quotas. Rerank down from the actually refined up output. A bonus costs
no new read *at that decision* but may change later routes and misses;
charge every changed route and all additional H2D payload. Do not use
future tokens or target labels. This is a layer-major language and byte
oracle, not the measured queue operator or an equal-H2D comparison.

One predetermined setting, no sweep. On A require ≥1% lower suffix PPL
than the original cached policy, improvement on both 32-window halves,
≤1% extra mean optional guest bytes and ≤6% extra whole-path H2D (4 GiB
placement). Only if all pass, run on the existing C development panel;
apply the same gates and independently report PPL against Q4. Never
open E. Do not change the measured live CUDA path on the strength of A
alone; enlarged staging, authentication and latency need real trials.

## A result: real improvement, too small to advance

On the **same** 64 calibration windows (3,072 positions after the 16-token
prefix), PPL fell from **12.0280 to 11.9824**, a **0.380%** reduction.
Both halves improved (−0.371%, −0.389%); 37/64 windows won. The paired
window-bootstrap one-sided 95% upper relative change is −0.151% on this
development set, not an independent generalization result.

The policy used an average of 174.30 bonus leaves per scored position.
Offline replay checked the complete ranking permutations and rebuilt each
miss, active mask and prefix dependency window by window. The *modelled* optional guest
read bill changed from 209.87 to 209.66 MB/token (−0.10%), after charging
the new down routes. Additional H2D payload is 24.27 MB/token, +1.65%
of the whole live 4 GiB baseline bill; this is **not** a transfer or clock
measured on an enlarged kernel. Cache size did not increase.

**The prespecified 1% quality gain failed.** No C run, live CUDA change,
new shard or new model. Do not combine this small oracle PPL gain with
the queued path's measured speed. The [ledger](evidence/mistral-v4-hot-path.sha256)
contains the full A scores, masks, traces and receipt. Portable replay:

```sh
PYTHONPATH=src:scripts python scripts/audit_v4_bonus.py "$e" "$old" "$conditional/panel" screen
```

Independent Mac replay agreed on every field and decision except the
last bit of the candidate's exponentiated PPL (absolute difference
1.78e-15). The original raw GPU data hashes agree exactly.
