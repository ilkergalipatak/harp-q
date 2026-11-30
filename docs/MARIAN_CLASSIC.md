# Classic encoder–decoder: Marian English → German

## Acquired and checked on WSL2, 2026-11-30

Publisher: Helsinki-NLP, [OPUS-MT English–German model card](https://huggingface.co/Helsinki-NLP/opus-mt-en-de/blob/6183067f769a302e3861815543b9f312c71b0ca4/README.md),
CC BY 4.0. Revision: `6183067f769a302e3861815543b9f312c71b0ca4`.
The original checkpoint is unchanged. Its [config](https://huggingface.co/Helsinki-NLP/opus-mt-en-de/blob/6183067f769a302e3861815543b9f312c71b0ca4/config.json)
describes a six-layer encoder plus six-layer decoder, eight heads, width 512,
FFN 2048 and Swish; this is a classic cross-attention Transformer, not the
exact weights/activation of the original 2017 paper.

Exactly eight public objects, **300,771,757 bytes**: one PyTorch checkpoint,
both SentencePiece models, vocabulary, tokenizer config, model config,
generation config and the model card containing the license declaration.
No dataset, second checkpoint, new Mixtral shard or model weights in Git.
The checkpoint alone is 297,928,209 bytes; publisher LFS SHA-256:
`da068344b1b0c20e6d4a8f77f48e06646b90d679029006b18579e68977206bdd`.
Other files matched their pinned Git blob IDs. SHA-256s of all eight are
recorded in `acquisition.json`; receipt SHA-256
`c5cf03c6a30385b5b73fddac43d64b27b5a11e513bf49061ceb612cf4404c0ae`.
WSL directory: `/home/ps-a/harpq-wsl-preflight.LPsJWC/classic-marian.wPmFHU`.
For an independent refetch to an empty directory:
`PYTHONPATH=src python scripts/fetch_marian_assets.py ASSETS RECEIPT`.

The network-isolated, CPU FP32 smoke loaded 74,410,496 parameters with
restricted weights-only loading. Greedy generation reached EOS on both
inputs; full teacher-forced argmax with finite logits matched 7/7 and
8/8 emitted tokens respectively (including EOS):

| Source | Actual output |
| --- | --- |
| The train is late. | Der Zug ist spät dran. |
| The book is on the table. | Das Buch steht auf dem Tisch. |

Smoke receipt SHA-256: `75062fb3b7b2c31d82cca49f44375a5f2da36e237bdbf7a857b3a96c661454b2`.
The two sentences check model/tokenizer integration only. **No quantized
Marian result, translation-quality estimate or GPU timing is claimed.**

## Next test: does demand loading transfer to a different FFN?

Marian has no independent SwiGLU gate. Select one of eight contiguous
256-channel bands by the energy of the current decoder Swish activation
before `fc2`; no reference logits, future tokens or target-side oracle
may enter the choice. Keep encoder output and attention KV resident.
Use the transposed 512 × 2048 output projection when packing input-channel
bands. For a 2-bit refinement, one selected band contains 32 KiB of codes;
two existing aligned 20-KiB HQRA frames imply 40 KiB of reads (1.25×).
Those are design expectations, not measured SSD bytes.

First match a banded matvec to a dense hybrid at identical input/selection,
including base-only execution when the residual is absent. Then compare
whole-decoder dynamic vs static equal-byte vs base vs full refinement on
fixed local sentences; separate teacher-forced logits, bytes and output
agreement. A held-out parallel translation set and a quality metric are a
separate step; a two-sentence smoke is not a substitute.

Follow-up: [six-layer demand pilot and negative equal-byte result](MARIAN_BAND_PILOT.md);
[frozen external WMT protocol](MARIAN_WMT24.md).
