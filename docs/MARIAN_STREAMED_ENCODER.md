# Layer-at-a-time Marian source encoding

Unlike an autoregressive decoder, the six encoder blocks are needed only
once per source sentence. Test actual lossless FP32 movement first, not a
new quantizer, selector or faster translation claim. Existing WSL assets
only. Use every source in the 12 authored test pairs in original order,
no WMT or German target as input. Batch 1, no inter-sentence weight cache,
4 GiB host, zero swap, isolated GPU 0. Compare two fresh processes:
all original encoder layers resident vs one reusable GPU weight arena.
Keep token and positional embeddings resident in both. The candidate
receives no original checkpoint or resident encoder block file.

Build six 4096-aligned block records from the sealed FP32 core. Authenticate
each entire record (SHA-256 and CRC32C), read O_DIRECT to pinned RAM, and
send only its actual parameter bytes to one reusable GPU slot. No read or
update of decoder weights/KV. For **each** source require equality of all
FP32 hidden-state words after each of the six encoder blocks and the final
output versus the resident GPU implementation. Reconcile exactly six
ordered file reads and H2D payloads per sentence; reject leaked original
weights, OOM, or extra GPU parameter copies. Use the same token IDs and
model config, no tunable subsets. Advance to full translation only if
all checks pass and peak PyTorch allocated memory for this encoder-only
workload falls by at least 48 MiB. Report requested/guest file bytes,
H2D and both allocator peaks, not device-wide VRAM or decode latency.

**Outcome: encoder gate passed on the RTX 4090.** Same 12 sentences,
96 source tokens and 72 block outputs; every FP32 digest and all 12 final
outputs identical. The resident path used six blocks of 12,609,536 B.
The streamed path authenticated one 12,611,584-B aligned block per layer,
then copied just its payload to the same 12,609,536-B GPU arena. The
120,039,424 B of common embedding/position tensors remained resident.

| Encoder-only workload | Resident | Streamed |
|---|---:|---:|
| Peak PyTorch allocated | 231,048,704 B | 168,001,024 B |
| Peak PyTorch reserved | 245,366,784 B | 171,966,464 B |
| Per-source encoder block file reads after setup | 0 B | 75,669,504 B |
| Per-source encoder block H2D after setup | 0 B | 75,657,216 B |

Peak allocated fell **60.13 MiB (27.29%)**, exactly five block payloads.
Over all sources the stream submitted 907,886,592 B H2D and observed
908,034,048 guest process read bytes, equal to the requested aligned
file bytes. Resident guest process reads were 3,035,136 B despite zero
encoder-block loads inside the sentence interval. Setup, including
resident weight upload, is not part of those traffic counters. These
are not physical NAND bytes. Streams share no state between sources
except fixed buffers and resident embeddings. WSL2/ext4, GPU 0, driver
610.88, torch 2.7.1+cu126, eager attention, TF32 off, two CPU threads.
Both arms recorded intermediate outputs for correctness; not a speed
test. It does not show that a whole translator fits in 160 MiB, give
a translation score or establish an advantage for encoder quantization.

Reproduce on the admitted WSL host with a fresh output directory:

```sh
bash scripts/run_marian_encoder_stage.sh "$ROOT" "$SRC" "$MARIAN" "$OUT" "$CRC_LIB"
```

Offline preparation may read the complete sealed shared state; the
stream worker cannot see it or the original checkpoint. The wrapper
uses two network-isolated scopes and mounts only the exact fixture for
each arm. On another machine, replay without model weights using
`scripts/audit_marian_encoder_stage.py CORE OUT MANIFEST_SHA RESIDENT_SHA
STREAM_SHA` and the old source panel/seal in CORE. The original WSL and
Mac reports are byte-identical. [Study pins](evidence/marian-streamed-encoder.sha256).
Running that launcher from scratch in a second directory reproduced the
same fixture digest, all hidden states, and the exact 63,047,680-B peak
reduction. Its own Mac replay also matched WSL. The repeat used the same
GPU and same 12 sources, not new test sentences.

### Next gate: real translation, not another encoder-only test

Freeze the same 12 source-only inputs, batch one, no downloads. Compare
the **same** calibrated dynamic six-fc2 decoder and wide code cache,
with only resident vs ME1 source encoding changed. Retain any original
embedding/LM-head storage ties: do not manufacture a memory saving by
duplicating the control's vocabulary weights. On the stream path never
install all encoder layers on GPU; discard the encoder weight workspace
after the source pass, before decoding. Keep the encoder output and
active decoder KV on GPU throughout generation. Require equality of
every greedy score row, emitted ID/stop, ordered band and actual optional
read/H2D bill for each source. Require six ordered ME1 reads per source
and **zero** during target decode. Report GPU allocation peaks from
model setup through translation, phase-specific peaks, cgroup peaks
and traffic separately. Whole-model acceptance: exactness and ≥48 MiB
lower full-run peak allocated; do not inherit that saving from this
encoder-only result. No WMT, timing or external-quality claim from
these 12 inputs. Do not proceed to a broader panel on a failed gate.

### Full translation: 12 authored sources

The registered gate **passed**. The control and candidate generated all
102 target IDs across 12 sentences (all EOS). Every full 58,101-value
FP32 score row, encoder output, ordered band, verified range and H2D
receipt matched. There were 612 actual fused decoder refinements per arm.
Four views shared the same trained vocabulary storage before and after
the move to GPU. Active self/cross KV stayed on GPU for all six decoder
layers at every step. The candidate never had the full shared checkpoint
in its namespace; it released the one-block GPU arena before each decode.

| Bytes, whole-model process | Resident encoder | Streamed encoder |
|---|---:|---:|
| Peak PyTorch allocated, setup included | 359,331,840 | 295,720,448 |
| Peak allocated during source / target phases | 358,768,128 / 359,331,840 | 295,720,448 / 283,674,624 |
| Peak PyTorch reserved | 360,710,144 | 308,281,344 |
| Peak 4 GiB no-swap host cgroup | 982,495,232 | 973,172,736 |
| Encoder requested file / H2D, after setup, all sources | 0 / 0 | 908,034,048 / 907,886,592 |
| Decoder optional file / H2D, all sources | 16,547,840 / 15,564,800 | 16,547,840 / 15,564,800 |

Whole-run allocated saving **60.66 MiB (17.70%)**, not the encoder-only
percentage above. Six encoder reads per source, none during target decode.
Each score row was copied to CPU for verification, not timed; the GPU
encoder output and KV, not the CPU digests, fed the actual next step.
This preserves the *same quantized decoder*, not FP32 translation quality.
Same hardware/configuration as above, no warm-up or clocks. Reproduce with
`bash scripts/run_marian_full_stream.sh ROOT SRC SIX ME1_FIXTURE NEW_OUT CRC_SO UNPACK_SO`.
The independent Mac replay required only metadata and small receipts;
[evidence pins](evidence/marian-full-translate.sha256).

### Next registered test: length and workload generalization

Use the **entire existing 256-source WMT24++ en→de free view** (170 documents),
in its stored order, with exactly the same workers and no previous cache
state per sentence. This is independent of the 12 authored sources, not
new or blind data for the project. No target text, teacher forcing, new
weights, tuning, time endpoint or document dropping. Test all greedy rows
up to the existing EOS/cap; require exact score/ID/stop, encoder-output,
ordered selection and replayed byte bills for every source. Exactly six
authenticated ME1 loads per source, zero in decode. The same whole-panel
peak allocated saving of at least 48 MiB is required, regardless of
context length. Retain failures and cap hits. A pass establishes a memory
trade-off on this panel, not better translation, lower physical disk reads
or faster generation. WMT reference scoring and clocks are separate gates.
