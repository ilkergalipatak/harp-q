# Two real 64-position Granite requests: correctness before clocks

Fixed pilot on the very first two scored 16-ID prompts in the sealed
context32 panel (not the two warmups). Run 64 positions, i.e. 16 supplied
IDs + 48 greedy continuations per request, no EOS truncation or substitution.
Use the same dynamic W6/W8 quantized publisher oracle, GPU 0 and cached local
weights. Require positions 1–32 to recover the old oracle's consumed IDs,
whole logit-row hashes and ordered layer routes; reset GPU KV between requests.

A separate native process sees only the two prompts, frozen certificate,
slot table, shared bank, inventory and paired expert pack. Same 224/288 and
384/320 MiB CPU/tracked-device caps, no swap. Use the serial certified reader
at both budgets to isolate correctness (no latency or superiority conclusion).
Charge the additional 1,572,864 bytes of resident KV; no KV paging. Reject
any difference in 128 full 49,152-vocabulary score rows, greedy feedback,
ordered selections of eight experts in all 24 layers, projection/depth,
source tier or exact file/H2D bill. Report even a first-position failure.
These are two regression prompts, not an independent language-quality set.

Notation correction: the initial prose said W4/W6. The pinned original oracle
and unmodified `dynamic` policy use W6 for all eight selected experts, with
the top two promoted to W8. The runs, control, and thresholds have not changed.
