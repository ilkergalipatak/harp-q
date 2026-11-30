# Marian: does less traffic actually shorten translation?

Registered before obtaining any new GPU clocks. Reuse the complete sealed
256-segment, 170-document WMT panel and the already physically qualified
[dynamic W4 + selected W6 band paths](MARIAN_BAND_CACHE.md). No external
downloads or changes to inputs, stop conditions, selection or arithmetic.

* Compare zero, narrow and wide retained-code budgets. For each of free
  generation then teacher forcing, run three rounds in fresh processes in
  order **Z,N,W / N,W,Z / W,Z,N**. This balances the position of each arm
  and the average period index. Reverse the 256 measured sentences only
  in the middle round. Before each period run the first two canonical
  sentences as unscored warm-ups. Cold model KV and band tags **per sentence**;
  no SSD cache flush or claim of cold physical NAND. GPU 0 only, batch one,
  4 GiB host, no swap, no concurrent GPU work. Slot budgets are not total
  VRAM limits. Preserve failed periods; do not drop slow segments.
* Synchronized host monotonic wall time, nanoseconds. Start the sentence
  before clearing tags and encoding source IDs; stop after consuming the
  last decoder result (EOS or limit). Record each decoder-call interval
  including select/read/verify/H2D/compute, finite and greedy checks, plus
  the target loss in teacher mode. Synchronize before the first decoder
  call to exclude encoder work from its interval. Report time to first ID
  separately from subsequent decoder calls. Exclude process/model startup,
  tokenization, scoring translations, receipt serialization and detokenization.
  Free sentence time is time to return generated **IDs**. Teacher time
  is not time to produce a translation. Don't compare the two clocks directly.
* Register two primary endpoints: mean whole sentence time and mean subsequent
  decoder-call time (discard only each sentence's first call for the latter).
  Pool identical segments/tokens over the three repeats in each arm. Require
  >=5% reduction in both vs zero, a one-sided paired 95% upper ratio <1 for
  both (5,000 bootstrap draws of whole **documents**, seed 620429; keep all
  repeats together), both endpoints faster in each of the three rounds,
  and p95 ratios <=1.02 for both endpoints. Report all comparisons whether
  or not all four cells pass. The bootstrap addresses document variability,
  not host-to-host or time-of-day variability.
* First require exact IDs, stop flags, bands, physical bytes and cached
  source/range/copy receipts against each prior archive, and **bit-exact**
  teacher losses. Audit worker identity, balanced order, fresh nonoverlapping
  intervals, cold budgets, no OOM and complete measured populations. Save raw
  ordered timing samples for Mac replay. No inference of new quality, faster
  physical NVMe or superiority over a measured static or external runtime.

## Result: the continuation became faster, not the first token

All four comparisons passed the registered gates on GPU 0. Same decoded
IDs, stop decisions, selected bands and physical byte records as the
corresponding earlier worker in **all 18** periods. All 18,215 losses per
teacher period were bit-identical to the incremental physical reference.
Each mean below pools three repeats of the same 256 segments; they are
not 768 independent sentences. Zero means no retained residual codes.

| Path / slots | Mean sentence ms: zero → cached | Mean subsequent call ms | p95 sentence ms | p95 subsequent call ms | Upper 95% mean ratios: sentence / call |
| --- | ---: | ---: | ---: | ---: | ---: |
| Free / narrow | 551.41 → 514.83 | 8.031 → 7.486 | 1156.86 → 1101.11 | 10.080 → 9.682 | 0.9440 / 0.9426 |
| Free / wide | 551.41 → 469.76 | 8.031 → 6.816 | 1156.86 → 976.68 | 10.080 → 8.511 | 0.8586 / 0.8555 |
| Teacher / narrow | 595.98 → 563.44 | 8.326 → 7.863 | 1180.43 → 1102.73 | 10.477 → 10.042 | 0.9550 / 0.9542 |
| Teacher / wide | 595.98 → 511.45 | 8.326 → 7.122 | 1180.43 → 1009.05 | 10.477 → 8.817 | 0.8637 / 0.8610 |

Free sentence means fell **6.63% / 14.81%**; subsequent calls fell
**6.79% / 15.13%**. Teacher: **5.46% / 14.18%** and **5.56% / 14.46%**.
Each primary endpoint was faster in **all three** rounds for all four
comparisons. There were 51,624 free and 53,877 teacher subsequent calls
per arm including repeats. First ID (encoder included): free zero /
narrow / wide **11.535 / 11.600 / 11.549 ms**; teacher **11.849 / 11.808 /
11.780 ms**. Every first-ID upper ratio exceeded 1; no TTFT gain established.

Single RTX 4090, WSL2/ext4, Windows driver 610.88, torch 2.7.1+cu126,
batch 1. Cold tags per sentence; retained GPU/host codes 192/384 KiB
(narrow) or 384/768 KiB (wide); host limit 4 GiB, zero swap or OOM.
Observed cgroup peaks 1,054,896,128–1,119,649,792 B, PyTorch peaks
373,749,248–376,616,448 B (not full device memory). The cached implementation
also uses preallocated pinned staging; the clock measures the whole path,
not the isolated causal cost of an SSD read. Other weights remain resident;
only six decoder fc2 projections use these bands.

Source `b3a292c`, WSL `wmt-study/clock-v1`. The 1,042 Linux Python tests
passed with no skips. The Mac reproduced the WSL report **byte-for-byte**
from the 18 raw GPU manifests/parts, original physical records and
frozen document IDs. [Ledger and result hashes](evidence/marian-cache-clock.sha256).
Replay: `PYTHONPATH=src:scripts python scripts/audit_marian_clock.py
WMT_STUDY CLOCK_V1 --ledger CLOCK_V1/receipts.sha256`. This is a latency
win over uncached **dynamic** selection, not over static folded weights or
another engine; it does not change the [FP32 quality decision](MARIAN_WMT24.md).
