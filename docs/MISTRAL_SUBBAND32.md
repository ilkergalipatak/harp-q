# Can buying one quarter of a V4 band improve language at the same byte bill?

Preregistered after the separate-role test. Keep every V4 weight, W2
parent, 128×128 quantization tile, 4D index and FP16 scale unchanged.
Only the physical granularity of optional children changes. In HQVS3201
each original 128-channel group has four 32-channel children. Up stores
32 projection rows and their scales. Down stores 32 input columns and
**duplicates** their original per-128 scale for every row. Authenticate
each subframe plus zero padding; bind projection, immutable source bank,
subband, stage, book and its own parent. Reopen against source bytes.
Do not call this a change to the public pack format or a speedup.

Up = 9 × 4096 B per correction; down = 11 × 4096 B per stage. Thus all
448 four-leaf bundles in one layer cost 20% more disk than the coarse
bank, before catalog. Compare exactly 3,220 pages/layer (=422,051,840 B
over 32 layers). Score four quotas (up,down1,down2,down3):
(84,176,48,0), (161,161,0,0), (205,96,29,0), (106,102,98,6).
For each compare the cheap shared energy ranking with the gate-first,
actual-intermediate second ranking. Do not fit a new map or change model
weights. A dense scoring worker must get its upper endpoints from the
**new** subframe files, not a hypothetical reprice of old results.

Select on calibration A against the frozen coarse split winner: lower
mean NLL in both halves and ≥0.5% pooled relative PPL improvement; lowest
eligible NLL, then name. Report every arm. If eligible, confirm one on
a new 64-window WikiText train panel D, seed 620516, disjoint from A/B/C
and all historical exclusions, vs coarse split, stock V4 and matched Q4.
Internal: both halves lower, ≥0.5% pooled reduction and paired one-sided
95% upper NLL <0 vs coarse split; also require upper NLL <0 vs stock.
Separate external upper relative PPL ≤+1%. No publishing reserve, no new
data. A candidate needs actual selected direct reads, fallback checks
and eventually live clocks before any systems claim.

## Result: finer purchases work, but did not close the quality gap

Mistral-7B-v0.1, WSL2 / RTX 4090 GPU 0, admitted 4 GiB host scopes
with swap disabled. The bank contains 57,344 small subframes. Rejoining
all four quarters recovers the original bodies exactly; both coarse
calibration controls reproduced their compact output bytes using only
the new files for corrections. Optional bank 2,466,250,752 B (+20%
vs original 2,055,208,960 B); index 1,835,008 B; catalog 4,708 B.
No new weights or data downloaded.

Calibration A selected (205;96,29,0) two-pass, 11.9274 PPL vs coarse
12.0280. On **fresh panel D** (64 windows; same histories within each
comparison, 3,072 scored targets; lower PPL is better):

| Path | PPL | Small minus this path, relative PPL | Paired 95% upper |
|---|---:|---:|---:|
| Stock V4/30 | 13.3201 | −0.563% | +0.445% |
| Coarse split | 13.2711 | −0.196% | +0.829% |
| Small split | 13.2451 | — | — |
| Matched llama.cpp Q4_K_M | 12.4853 | +6.086% | +7.834% |

Only 32/64 windows favored small over coarse. Neither internal nor
external gate passed. These are development results, not publication
reserve or self-fed generation. Do not compare absolute scores across panels.

**Independent operator check**, D row 0 / position 16 at each of 32
layers, not a token-throughput measurement. With healthy files, 9,632
direct requests, all admitted, 422,051,840 optional guest bytes; measured
cold parent/map/table/exception/index reads 1,078,857,728 B. The 2,560
coarse calls cost the same optional bytes. Actual SSD controller/NAND
traffic is not observable from these guest counters.
Wrong-file and missing-file checks for layer 0 up and layer 17 down
each rejected exactly 301 requests. Foreign bytes remained charged;
missing files charged zero for these requests (408,862,720 B total).
Reranking on the fallback intermediate changed 12 down-group depths
in layer 0. All ordered purchased ranks, offsets, lengths and admissions
matched the independent dense reference; max relative L2 1.26e−6.
The physical FP32 single-token and batched paths disagreed on the order
of two **unpaid** down groups at layer 10 (indices 288/289); full rank
identity is not claimed. Both permutations and paid order are checked.

From a checkout, with `PYTHONPATH=src:scripts`, run:

```sh
python scripts/audit_split_purchase.py "$study" "$prior" --physical
python scripts/audit_subband32.py "$study" "$prior" --confirm
python scripts/audit_role_reads.py "$study" "$prior"
```

On WSL, add `--bank` to the second and `--raw` to the third for
the large local files. Run `sha256sum -c` with the
[model-free evidence ledger](evidence/mistral-split-and-subband.sha256)
from the study directory. No public format or deployment default changed.
