# Does a strong exact W4 endpoint fit the incumbent progressive packets?

Price preflight, registered before scanning bytes. Only the **up** projections
of the existing pinned Mistral Q4_K_M (not every tensor in that mixed GGUF
is Q4_K). Use all 32 × 112 stripes, actual HARP coactivation row order,
128 rows × 4096 inputs per purchased stripe. GGUF Q4_K blocks span 256
inputs; this experiment needs the entire stripe as a unit, not independently
decodable adjacent 128-column tiles. No new pack format, model or claims of
novelty for bitplanes/DEFLATE. Q4 source: existing llama.cpp b6000, commit
4762ad7, gguf-py Q4_K dequantizer. No new language texts or downloads.

For each nibble q store high two bits in the executable parent, the
low two in its dependent child. All 16 original scale/min bytes per
256 weights are in the parent. At W2 use 4*high+1.5; at W4 restore q
exactly. Transpose the 16 metadata bytes into 16 byte streams, concatenate
the packed high plane, compress once per stripe with zlib level 6. Leave
the low plane raw. No dictionary training, switching compressors or tuning
on oversize stripes. Charge 152-byte integrity header, 4-byte stored length,
4 KiB alignment for each new frame and 4 KiB for a new shared descriptor.
Check byte-for-byte restoration of **all** original Q4_K blocks; compare
sampled executable W2 weights with the vendor decoder's midpoint. Abort
if the GGUF layout, tensor geometry, maps or hashes differ. Capacity gate:
every parent ≤37 pages and every child ≤35 pages; parent bank plus descriptor
must not exceed stock parent bank. Report resident expanded-parent bytes
separately. Passing storage price is NOT proof of equal runtime RAM/H2D,
adequate W2 quality, latency, or equality to whole-model Q4_K_M.
If it fails, report by how much without silently allowing extra RAM or
purchasing fewer leaves; no full-model clock or promotion.

### Separate second candidate, registered after the all-metadata parent failed

First candidate restored every block, but **all 3,584 parents require 38
pages**, not 37. Children take 33 instead of 35. Whole-bank size doesn't
excuse a parent overflow: the JIT path must execute when no child is read.
Do not change the compressor or budget. Instead make the **affine scales
themselves progressive**: base retains both original FP16 globals and the
high four bits of each 6-bit scale/min pair. A child contains their exact
two low bits and the weight-index low plane. W2 uses midpoint 1.5 for
each missing field (scale, min, weight index); W4 restores original bytes.
Thus compared to candidate 1 exactly 4 B per GGUF block move from the parent
to the child before compression. Same zlib-6, raw child, framed price gates,
weights/maps and complete scan. Validate W2 against the mean of four
vendor-decoded quantization/metadata corners. No language or speed claim.

### Full-model language gate after the second price pass

Persist the *same* frame stream in a new private bank; require the sealed
ordered digest and price grid, original Q4_K dequantized values, frame
ancestry, and catalog+descriptor+parents no larger than stock parent cost.
Run an isolated layer-major GPU-0 Mistral evaluation on A only, unchanged
20/60/12/0 purchases. Compare baseline, complete transformed up bank,
only its unpaid W2 and only its paid complete W4. Crosses are diagnostic
complete endpoints, never mix bytes from incompatible parents. Require
≥1% lower PPL vs stock, improvement on both halves and upper paired NLL
<0; external upper relative PPL ≤+1% vs the pinned Q4_K_M scored on the
same targets, reported separately. A is development, not a new corpus.
No E/serving change, latency or whole-model Q4 reproduction claim.

## Result: exact paid representation fits; full Mistral does not improve

All 1,879,048,192 up weights, **7,340,032** original blocks, in both
price preflights. The first layout needs 38+33 pages per stripe; the
second needs **36+35** everywhere, vs incumbent **37+35**. No stripe
overflows in the second layout. 3,584 sampled W2 blocks match independent
vendor midpoint evaluations exactly in each scan. Re-emission verified
the same ordered parent+child frame digest and all 1.879B decoded W4
weights against the pinned vendor FP32 decoder. No new model downloaded.
For the funded layout, parents plus descriptor are 528,486,400 B vs
543,162,368 B stock; even charging its separate 500,314 B catalog rounded
to 4 KiB leaves room. Both child banks occupy 513,802,240 B. **Not equal
expanded residency:** an uncompressed high-plane/scale parent needs
557,842,432 B vs 528,482,304 B (+28 MiB). There is no live decompressor
or end-to-end inference time for this design. Both price-only workers
reached their 4 GiB cgroup cap without OOM; no RAM headroom claim.

GPU quality worker: WSL2/ext4, physical RTX 4090 GPU 0, driver 610.88,
torch 2.7.1+cu126; FP32, deterministic matmuls, TF32 off, isolated
4 GiB host scope, no swap. Full 32-layer Mistral-7B-v0.1 graph with
layer-major dense intermediates; unmounted Q4 GGUF, BF16 source and
targets. Stock score file reproduced the earlier A baseline exactly.
The independent auditor rehashed all 64 bank files and all complete
score files. Same 422,051,840 logical optional bytes/position, not guest
read measurements.

| A, 64 windows × 48 suffix targets | PPL ↓ | vs stock |
|---|---:|---:|
| Incumbent V4 | 12.02804 | — |
| Only new unpaid W2 | 12.09705 | +0.574% |
| Only new paid W4 complete endpoint | 12.06140 | +0.277% |
| Both new endpoints | 12.08828 | +0.501% |
| External Q4_K_M full model | 11.68322 | — |

Both-endpoint half changes +0.371%/+0.630%, 30/64 window wins; paired
upper vs stock +1.681%, vs external +4.888% (point +3.467%). Neither
gate passed. Exact Q4_K **up** blocks do not reproduce the probabilities of
a complete mixed Q4_K_M model whose other projections, auxiliary tensors,
arithmetic and backend may differ. The two crosses are not additive.
Do not promote this bank, time it as a new serving path, open panel E or
move to a different model family on this evidence.

The [ledger](evidence/mistral-q4-affine.sha256) binds the price grids,
bank catalog, score files, independent report and tests. Private archive
SHA-256 `499ca49753697ba9e85ed5aa276e7c8e1f230c8b5bfde71f144a713f1da3329b`;
raw model frames are not in Git or the portable archive. Mac recomputed
the same report; external exponentiation differs by 1.78e−15, no decision
or HARP value differs. For reproduction use existing pinned sources:

```sh
# gguf-py from the installed 4762ad7 checkout on PYTHONPATH; each in its own 4 GiB scope
python scripts/price_q4_endpoint.py "$gg" "$maps" "$crc" "$empty1"
python scripts/price_q4_endpoint.py "$gg" "$maps" "$crc" "$empty2" --affine
python scripts/price_q4_endpoint.py "$gg" "$maps" "$crc" "$d/q4-affine-bank-v1" --affine --emit
bash scripts/run_conditional_up_wsl.sh affine-screen "$r" "$d" 81da0c5b7252be666b33e21101cb2dc9e9c43db53168a9f5ac9c912b2b9aca6b
python scripts/audit_q4_affine.py "$d" "$panel_a" "$d" "$d/regret-q4" "$fresh_json" --raw
```
