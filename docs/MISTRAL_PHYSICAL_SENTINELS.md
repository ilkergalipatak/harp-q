# Does autonomous Mistral streaming reproduce quality away from the diagnostic examples?

Freeze before the first sentinel forward. These are new **physical histories**,
not new corpora or held-out-from-all-analysis texts: the sealed 512-window
panels already have dense HARP and external llama.cpp Q4_K_M quality results.
Take the midpoint of each contiguous quartile, zero-based row 64, 192,
320 and 448, in both WikiText and Shakespeare. Selection uses neither loss,
cutoff margin nor route. No fitting, page hints or oracle-aided fallback.

One fresh dense64 quantized forward and one autonomous physical 16+48
teacher-history forward for each (source,row), in that order. Alternate
which source runs first between quartiles. All workers: same RTX 4090 GPU 0,
4 GiB host RAM, zero swap; reuse existing physical packet/queue/kernel and
sealed model metadata. The sandbox sees the row's 64 inputs only, never
the final target, dense choices, comparator scores or full panel. Eight
physical rows bound the pilot to about 0.65 TB of logical continuation file
reads. This is not a throughput comparison or a second hardware test.

Compare all scores, ranked pages, greedy IDs and actual file/H2D receipts.
Report both (1) strict stream-vs-dense64 tolerance (max absolute ≤0.003,
max relative row norm ≤1e−4, no set/greedy changes) **per row** and (2)
whether physical 64-target NLL is within 1e−4 nat/token of the archived
batch64 HARP score on each row. Report measured physical minus archived
Q4_K_M NLL / descriptive relative PPL separately by source. Four windows
per source are not enough for a publication noninferiority decision.
Do not discard a failing row, pool windows across sources, or transfer the
512-window dense confidence interval to physical execution.

Use the [sealed teacher64 launcher](MISTRAL_TEACHER64.md#reproduction)
with `--sentinel-rows` instead of clamp/capture flags, in a fresh study.
Keep the two model processes in distinct scopes, the original teacher64
row-zero results unchanged, and all logits and packet plans out of Git.
