# Sustained V4 replay on two previously untimed histories

Register before timing: use existing sealed C rows 16 and 48 in index order;
the cache placement was fitted on A and must not change. These are new latency
histories, not a new language test set. Each full Mistral-7B run consumes all
64 history tokens serially, carries its own GPU KV, warms up on the first 16
and measures the remaining 48. Targets and dense ranks are auditor-only.
No new downloads. Physical WSL GPU 0, 4 GiB host limit, zero swap, eight
host gate threads. Defer longer 2 GiB runs until this replication is known.

Three arms: blocking queue HARP, queue HARP with parent DMA overlap (add
four-worker frame verification only if its independent 4 GiB gate passes),
and the same Q4_K_M control with ten GPU layers as the smaller-board study.
Compare HARP candidate → blocking → Q on row 16, Q → blocking → candidate on
row 48; repeat in reverse order on each row. Sample total board memory at
250 ms for all arms. Report per-row receipt hashes, mean and empirical p95,
guest reads and peak memory; do not label guest reads as NAND bytes.
Require bit-identical live HARP logits/routes across arms and repetitions,
unchanged traffic, and ≥10% mean and p95 gain in *every* internal pair.
Report external quality and speed even when they defeat the proposal.
Small, correlated histories cannot establish a population-level speedup.

## Results: the internal speedup replicates; the external gate fails

Same Mistral-7B-v0.1, [host/driver/CUDA and parent protocol](MISTRAL_V4_PARENT_OVERLAP.md).
Both prior 4 GiB gates passed, so C below uses overlap **and** four-worker
verification. H is the original synchronous queued path. Q is llama.cpp
b6000 Q4_K_M, 10/33 layers on GPU, eight CPU threads, same histories,
host cap and zero swap. Single user; these are decode step times, not
TTFT, batched throughput or free-running generation.

| C panel row / sweep | H mean / p95 (ms) | Candidate mean / p95 (ms) | Q mean / p95 (ms) |
|---|---:|---:|---:|
| 16 A | 845 / 908 | 362 / 415 | 72.5 / 90.7 |
| 16 B | 844 / 923 | 349 / 398 | 68.4 / 73.0 |
| 48 A | 834 / 897 | 342 / 373 | 73.5 / 94.2 |
| 48 B | 832 / 907 | 345 / 390 | 69.7 / 85.4 |

**Internal:** mean −57.1–59.0%, p95 −54.3–58.5% in all four pairs.
All HARP arms/repeats produced bit-identical live vocabulary logits
and packet routes on the same row. All 8,192 distinct role decisions
(2 rows × 64 input positions × 64 roles) bought exactly the independent
layer-major oracle's packet sets at every precision; 16 role rankings
differed only in order. No top-1 discrepancies vs that oracle across
128 positions; largest absolute target NLL difference <0.000093.
The worker receives its complete sealed 64-token input file but passes
one token at a time to the model. It cannot access targets, the 65th
token, oracle decisions or the original BF16 shards. It reads the
currently needed weight components from the packed bank; the complete
model is not loaded into VRAM. Active KV stays on GPU.

Warm guest reads stayed exactly the same across treatments and repetitions:
225.03 MB/token on row 16, 201.43 on row 48. This is guest block I/O,
not physical NAND telemetry; no comparable Q4 per-token read receipt.
All HARP runs reserved 1,594 MiB in the CUDA allocator, with 2,078 MiB
sampled on the whole board vs Q's 1,786 MiB. Host peaks were at most
3,672,887,296 B for HARP, 4,294,967,296 B for Q. No OOM in either.
Same **limits**, not identical memory residency; Q uses more guest RAM
and less sampled GPU memory. The 250-ms monitor is not a hard VRAM cap.

**External:** HARP was 4.65–5.10× slower on mean decode latency. PPL
on the 96 **unique**, non-warm-up targets was 6.1522 HARP vs 5.8397
Q (+5.35%); individually 6.2307 vs 6.0587 and 6.0746 vs 5.6286.
Do not count repeated targets twice or extrapolate two windows to
Mistral as a population. Do not promote MoE or the classic Transformer
on the strength of a systems-only improvement on Mistral.

## Replay the receipt

WSL driver and binaries as in the linked parent study; history-control10
SHA-256 `8b2e0baa63d8fa104245d01a71b4346b1d506db5c72310af8b77e7cb7d6248eb`.
`run_v4_histories_wsl.sh ROOT D EXT` uses existing model files and the
audited gate report; use fresh output paths. The [59-file ledger](evidence/mistral-v4-history64.sha256)
covers all 12 receipts, scores, board samples and the pinned executable.
Private archive SHA-256 `154b7460638c44d539c6f2e3120ef6dd26dcd99a2c8b922c2fbe11b137cfa022`.
All files verified on Mac; both short and long replay JSONs byte-match WSL.
1,705 Python cases ran on each host (36 explicit skips on Mac, 26 on WSL);
Mac CTest configured CUDA OFF and reported no failed tests.

```sh
PYTHONPATH=src:scripts python scripts/audit_v4_histories.py "$history_archive" "$split_evidence/panel" "$reuse_evidence" "$new_report"
```

## Separate diagnostic: why the existing language gate is still open

This is a **post-hoc description of the 3,072 archived C targets**, not
the 96-token latency subset or a new test set. Pair the two predictions
at every position. The signed sum of (HARP − Q4) target negative
log-likelihoods, in nats, partitions without overlap:

| Top-1 outcome | Positions | Signed NLL sum |
|---|---:|---:|
| Both correct | 1,363 | +21.85 |
| Only HARP correct | 56 | −24.84 |
| Only Q4 correct | 102 | +65.06 |
| Same wrong prediction | 1,270 | +67.76 |
| Different wrong predictions | 281 | +35.13 |

Positive means HARP assigned less probability to the correct token in
aggregate. The same top-1 accounts for 89.60 of 164.95 net nats (~54%);
it is not just a handful of changed greedy IDs. HARP won on mean NLL in
19/64 windows, PPL 13.0696 vs 12.3863. This partition does **not**
establish miscalibration or which weights caused an error. A useful
next discrimination is to fit one scalar logit temperature for each
method independently on identical A-fit windows, check disjoint A windows
without refitting and compare both unscaled and calibrated NLL at fixed
argmax. A development-only gain in likelihood would not improve greedy
accuracy or make the quantizer faster. Keep panel E sealed.

```sh
PYTHONPATH=src:scripts python scripts/audit_v4_quality_partition.py "$split_evidence"
```
