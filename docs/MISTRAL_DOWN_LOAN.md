# Same-layer common scratch loan: Mistral-7B

Registered before GPU execution. Starting point: the [144 exact DMA windows](MISTRAL_MIDDLE_PROOF.md#down-projection-ownership-screen-qualifies-for-an-ab-not-yet-a-win).
Use only physical WSL 4090 GPU 0, the original hybrid high endpoint,
retained KV, 1,472/1,536 MiB host high/max, no swap and 2,560 MiB
board/allocator bound. Keep coupled-group read-ahead. Prefill and all
resident projections are unchanged. On decode only, select down_proj of
layers 23–31. After the first verified base in the same layer reserve
the original common scratch for that layer's known miss. B = existing
foreground path; S = same loan worker at demand; E = early read and SHA.
Borrow the checked memoryview, never a second whole extent or cache.
Hold through blocking H2D; reject intervening reads, stale generation,
short/damaged/substituted views. Drain outstanding work on abort.

Require an actual fault fixture and two separate S/E instrumented
processes first: same full scores/KV, direct fd/offset/size multiset,
per-forward physical H2D, nine exact target transfers per decode, none
in prefill. Prove dependency, scratch identity, source read and SHA,
early dispatch, join and full H2D bytes before release. Then time
B/S/E, E/S/B, S/E/B, B/E/S, using four pairs of development rows
40–47, warm row 4, one 16-token prefill and eight single-token decodes.
Require >5% lower median sum of nine forwards, ≥6/8 paired wins and
non-worse pooled decode p95 vs **each** control. Conditional on both
passing, repeat E in fresh processes interleaved with eight cold-checked
native Q4_K_M controls and apply the same external gate. No new model
downloads, held-out quality evaluation or cross-family promotion.

First pair rejected before clocks: 0/144 ambiguous serial windows, but
7/144 early H2D end timestamps lay after the framework-return marker
despite exact source bytes. Exact logits do not certify DMA lifetime.
This does not distinguish physical lateness from host/device timestamp
mapping error. Preserve this pair. For a fresh S/E pair, record a CUDA
event on the upload's current stream, synchronize and require positive
completion **before releasing** the scratch, in both uninstrumented and
instrumented paths. Report framework return separately. No clock
tolerance or sleep added; require every entire CUPTI transfer in its
join-to-confirmed-completion interval before opening clocks.

Secondary, descriptive (not a selection gate): report the prefill and
each of eight decode positions separately using the same paired
requests. Do not pool the internal and conditional external panels.
If the external gate fails, test whether extending the **same nine
nonresident targets** to prefill could plausibly explain the remaining
request gap. Use the archived physical incumbent prefill trace to
check actual demand and transfer ownership. Compare the per-extent
minimum of measured service and the in-layer window with the observed
gap; this is a fixed-trace diagnostic, not a speed estimate. Do not
promote a decode-only or phase-specific win in place of the primary.
