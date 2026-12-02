# Does a temporary decoder FFN refinement gap change Marian's KV?

Mechanism test, not translation evaluation or a selector trial. Use the
original 12 authored source-only ME1 sentences in order, *not either WMT
panel*. Full EN→DE encoder streamed one block at a time; decoder and
self/cross-attention KV on GPU; unchanged sentence-local wide band cache.
Reuse the original ordinary W4 parents and selected W6 bands. On WSL
GPU 0 compare intact, block 0 gap, block 5 gap. Defer just the chosen
fc2 band at zero-based decoder steps 2–3, even if cached, without
accessing its file, host or GPU cache entry. Restore at step 4 and
generate freely up to normal EOS/cap. No reference translation in the worker.

Require intact to reproduce each original generated ID, 58,101-way score
digest, encoder digest, band selection and transfer bill. Measure actual
fetch/upload calls, not just the scheduled bit depth. Record **digests
only** of the six layers' whole self K/V, newest self K/V and cross K/V
at each step; keep active tensors on GPU, no serialized KV or paging.
If consumed IDs differ, run a healthy model on exactly the intervention's
consumed IDs before attributing differences to cache state. Freeze outcomes:
token branches, exact restored rows, which layers' cache(s) differ, file/H2D
delta per source. The architectural prediction is exact same-history
recovery after a last-block fc2 gap, not necessarily identical free text;
an early gap can alter downstream self K/V but should not alter cross K/V
derived from the unchanged encoder. Do not infer quality or latency wins.

## Direct KV witnesses

Three fresh 4 GiB/no-swap scopes on Windows/WSL2 ext4, CUDA-visible RTX
4090 GPU 0, driver 610.88, PyTorch 2.7.1+cu126, deterministic eager FP32,
TF32 off, batch one, 12 independent greedy requests, normal EOS.
Intact matched all 102 old full-vocabulary score digests and all selected
bands. Encoder read six original ME1 blocks once per source, retained
the GPU encoder result and then released its block arena. The 2 GPU/4
host slots per decoder projection were reset only at sentence boundaries.
Tracked GPU allocator reservation was 308,281,344 B in each arm. No timing
measurement: scoring and KV hashing deliberately synchronize.

| Result over the 12 authored sources | Block 0 | Block 5 |
|---|---:|---:|
| Changed score rows during gap | 24/24 | 24/24 |
| Different free token sequence | 0/12 | 0/12 |
| Exact score rows at restored steps 4..EOS | 0/54 | 54/54 |
| Whole self K/V different on each restored step | layers 1–5 | none |
| Newest self K/V different on each restored step | layers 2–5 | none |
| Cross K/V different on restored steps | none | none |
| Actual selected-band file / H2D change, all requests | −286,720 / −491,520 B | −450,560 / −524,288 B |

This separates **old state** from **new writes**. On recovery layer 1's
new self K/V exactly matched the healthy token again, while its history
still contained the changed entries from steps 2–3. Deeper layers' new
entries still differed. The source representation and all cross K/V
matched. A greedy-token-only test would miss the entire early effect.
No state tensor was written to disk. Both audits reproduce JSON SHA
`566c66a143b62e6c22ec3b665304da6e9d1ee187a7c7c62ad5e06620b5cc3feb`.

Follow-up registered after the three-arm result: repeat the early gap on
the same 12 sources. Before consuming position 4, take the healthy prefix
of the *live* self K/V (positions 0–1), reuse the existing encoder output
and all cross K/V, replay just the two actual input IDs at 2–3 under
intact weights without emitting tokens, then continue. Do not rewind
weight caches or re-encode. Require the original early prefix, both hidden
forwards and every restored visible score/self/cross KV to match their
appropriate sealed controls. Count physical band transfers including the
hidden calls; do not equate this diagnostic with a serving policy.
