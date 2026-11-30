# Eight-page Mistral: can the quality-qualified implementation actually enter 2 GiB?

Prospective diagnostic, not a race. The earlier [small allocator pilot](MISTRAL_SMALL_BANDS.md)
used **4 GiB** host memory. On the first eight-page process its 2,123,366,400 B
RAM arena alone left less than 24 MiB of a 2 GiB envelope for everything else.
Test the same frozen model, not a smaller model or a different precision.
No new download or held-out outcomes used to set these quotas.

* Four fresh no-swap scopes on WSL2 GPU 0: 2/4/4/2 GiB. At both envelopes
  keep 1,008 MiB eligible GPU slots, 1,728 MiB **PyTorch** ceiling,
  row-streamed embeddings and the exact same mandatory prefix table and
  selected 59 eight-page bands per up projection. Use 384 MiB eligible
  host slots at 2 GiB (historical tight host pool); at 4 GiB retain the
  previous 2,048 MiB. No CPU down-product, speculative scan or cached KV on SSD.
* Reuse the two previously archived 12-ID real histories, with all 224
  projections at every position, reset KV and tags between requests.
  Reverse request order in the second exposure to each cap. Only source
  receipts and per-layer choices may drive demand; never mount old results,
  original BF16 projections or dense oracle into the worker.
* Count actual file and H2D weight bytes (including embedding row), mandatory
  source tiers, and guest process read-byte deltas separately. Compare full
  logits and per-layer selected pages to both the sealed earlier physical
  outputs and independent quantized dense references. Recompute the
  expected cold/warm bill from the actual slot geometry. Require complete
  parity, distinct scope receipts, no OOM and reported peaks under each
  applicable cap on **both** repeats before calling that host envelope
  admitted. Preserve incomplete, failed or killed attempts; never count
  a missing receipt as proof of OOM or success.
* This is **not** a cold launch benchmark, statistical throughput comparison
  or proof of 2,560 MiB total client GPU residence. CUDA context, outside
  allocator and driver allocations are not capped by a torch fraction.
  Native Linux with a whole-client witness remains necessary for the
  two-budget external latency decision.

## Result: both host budgets admitted; narrow RAM costs 2.05× the reads

WSL2/ext4, RTX 4090 GPU 0, driver 610.88, torch 2.7.1+cu126, batch 1.
All four fresh processes finished without OOM or swap. These are two
**matched histories** of 12 positions per process (96 forwards, 24 distinct
positions); each request starts with empty weight tags and fresh GPU KV.
The table reports each of the remaining eleven positions, not a timing average.

| Host cap | Mandatory projections from GPU / RAM / file | Weight file bytes / warm position | H2D bytes / warm position | Measured cgroup peaks (B), repeats 0 / 1 |
| --- | ---: | ---: | ---: | ---: |
| 2 GiB | 101 / 30 / 93 | 3,475,251,200 | 3,803,717,632 | 2,147,483,648 / 2,030,551,040 |
| 4 GiB | 101 / 87 / 36 | 1,697,128,448 | 3,803,717,632 | 3,925,397,504 / 3,775,430,656 |

Same 1,056,440,320 B GPU slots and 1,634 MiB torch reserved peak in all four
processes. RAM slots actually used: 397,541,376 vs 2,123,366,400 B. Losing 57
RAM-resident projections adds 1,778,122,752 file B per warm position (+104.77%)
without a change in H2D. Guest process read-byte deltas equalled the file bill
at all 88 warm positions; they do **not** measure physical host SSD/NAND bytes.
After tag reset, both budgets requested 4,973,928,448 file B and 4,860,157,952
H2D B at position 1. The first narrow process hit its limit exactly and
`memory.events:max` advanced by 668 (zero on the other three). Successful
short requests do not establish headroom for longer contexts or concurrency.

All final FP32 logits and ordered page IDs were bit-identical to the previous
physical execution. Against the independent dense quantized oracle every
greedy token and selected page **set** matched; one WikiText rank ordering
differed without replacing a page. Worst absolute logit difference 0.0002471
(rounded up). The Mac recomputed the [same report bytes](evidence/mistral-micro-host-admission.sha256)
from the raw archives. WSL archive `qconfirm.935ocF/micro-host-v1`, worker
`7ac5a3f`, auditor `7f6f343`. No latency or total GPU admission claim.
