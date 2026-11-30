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
