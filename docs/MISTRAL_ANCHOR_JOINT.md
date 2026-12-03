# Four cold-exact matrices in one live Mistral request

Registration before launch. On Windows/WSL2 physical RTX 4090 GPU 0,
use exactly layers 4, 14, 16 and 26 whose two-prefix file identities were
[previously verified](MISTRAL_ANCHOR_LAYER_PRICE.md). Run four existing
16-token prompts, batch 1, nine greedy predictions/eight true feedbacks.
Each prompt gets a fresh original and a fresh four-target process.
No new assets, prompts, restored KV from disk, tuning or timing panel.

Change only how those four down weights are supplied. Keep the model's
original unsplit native GPU expansion and linear operation. Read each
weight exactly once at its point of use, also for 16-token prefill.
Verify physical ownership: four independent catalog identities, 129
aligned direct reads/target/call incl. index, ≤30 MiB each; zero target
retention on host and GPU, common 512 KiB aligned staging, single
existing packed host and dense device scratch. No target gets credit
for hits from the original memory placement. Independently report native
storage/H2D, unchanged off-target traffic, guest process read counters,
owned RAM/GPU cache and sampled board. Slot savings are not board/RSS
savings. GPU KV always resident; hash-only validation.

Require all four actual activation and projection digests in order at
each step equal the fresh original; all raw 32k score vectors, complete
KV digests and generated IDs must equal the archived **unsplit** stock.
Fail on a wrong dependency, actual input token, tier, billed bytes,
or tensor identity. Any host high event vetoes clocks; retain failures
and distinguish functional checks from resource qualification. This
is four Q4_K targets in a mixed model, not a new whole-model codec.
