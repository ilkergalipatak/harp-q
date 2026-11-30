# Marian six-decoder-FFN experiment: frozen protocol

Fixed before building the derived pack or examining scores. The exposure
is only the six decoder fc2 projections, not all Marian weights. Other
model components, encoder state and decoder KV stay on GPU. No new data.

Transposed HQRA group128, static W4 core; optional third stage yields W6.
Read precisely the two adjacent 128-input rows covering one of eight bands
per fc2 invocation, by aligned O_DIRECT; authenticate the dependency, CRC
and manifest digest before copying only the codes to the GPU. Compare to a
separate process using dense levels derived algebraically from the original
weights. FP32 compute, TF32 off, no timing claim. Maintain caches across
target positions but never across sentences.

Panel: four fixed authored English–German pairs for selecting the strongest
static band by per-layer activation-energy votes at W4, then twelve other
pairs for testing. Freeze the text in the runner before scoring. All arms
score the same teacher-forced target tokens including EOS. Compare FP32,
W4, full W6, static one-band W6, dynamic strongest-band W6, and the same
dynamic request with its residual file physically unavailable. Dynamic
selection sees only the current layer's Swish vector; ties use lowest band.

Require identical selected bands and top-1s to the dense hybrid and
full-vocabulary logits within atol=0.002, rtol=0.00002. Missing optional
files must produce exactly W4 logits and zero optional reads. Expected
optional traffic/token: six times 40 KiB for dynamic/static vs six times
320 KiB for full W6; the latter is a full-read counter only if measured.
Archive offsets, lengths and panel IDs; fail on any unexpected range.
Report mean target NLL, top-1 vs FP32, sentence wins vs equal-byte static.
Directional pilot gate: dynamic beats W4 and static in mean target NLL
and beats static on a strict majority of sentences. Even a pass is not
population-level translation evidence, a whole-model memory cap or speed.

## Result, WSL2 GPU 0 (2026-11-30)

The functional gate passed; the equal-byte quality gate **failed**.
All arms agreed with FP32 on the top-1 of 101/101 actual targets
(97 were the authored target). Token-weighted NLL, lower is better:

| Six fc2 projections | Target NLL | Optional file KiB/token | Optional H2D KiB/token |
| --- | ---: | ---: | ---: |
| FP32 | 0.330878 | — | — |
| W4 | 0.347954 | 0 | 0 |
| Full W6 | 0.332037 | 1,920 | 1,536 |
| Static one-band W6 | **0.338367** | 240 | 192 |
| Dynamic one-band W6 | 0.339354 | 240 | 192 |
| Dynamic, no residual files | 0.347954 | 0 | 0 |

Dynamic beat static on **4/12** sentences and chose its calibrated band
on 149/606 layer visits. Do not tune on these 12 examples. The demand
worker could see neither the original checkpoint nor dense oracle. W4
and signed scales were resident on the GPU; **only** the third stage
streamed. All-vocabulary logits matched the dense hybrid (max absolute
8.59e−6, no route/top-1 differences). Four separate instrumented replays
gave bit-identical end logits to their original runs. Independent FP64 at
identical inputs passed for all 2,424 fc2 calls (max absolute 7.11e−5).
Hiding third-stage files gave exactly W4 logits. KV was never paged.

File reads include framing (240/192 = 1.25×). A separate Linux replay
matched guest block-read counters: 24,821,760 bytes for dynamic/static,
198,574,080 full, zero missing. **87.5% less optional traffic** does not
mean 87.5% less total traffic, lower latency or fewer physical NAND reads.

WSL2 6.6.87.2, ext4, RTX 4090, driver 610.88, torch 2.7.1+cu126, no
network, 4 GiB host/no swap. Artifacts: `six-fc2/` in the
[Marian WSL directory](MARIAN_CLASSIC.md). Eight-arm audit SHA-256:
`2c3575a4be14d11a4e31abeb387268f1cdc231c1783f4d5f7912241cab1ee9ed`;
projection replay `fb5419a7d105c4853cf73cefed883baadcf8ad02992349404b7ca479051fdcc2`;
disk replay `3e199486f71ce48f56cb2d0313583a4a10766bc90ddcfc2cee48dbc4775ee9c8`.
Use `audit_marian_bands.py ROOT PIN...` (eight ordered pins from audit),
`audit_marian_projections.py ROOT AUDIT_SHA PIN...` (four replay pins)
and `replay_marian_disk.py ROOT AUDIT_SHA` on Linux.
