# Can the physical packet worker reproduce a scored 64-position history?

Registered before launching GPU workers. WSL2 GPU 0 only; no new data,
weights, placement tuning or clock. Use row zero in the original order
of each 512-window confirmation panel (WikiText and Shakespeare),
regardless of its loss. Reuse sealed model, map, 59 eight-page bands per
layer, offline sandbox and eight-thread host worker. Give the worker
only the first 64 IDs, never the final shifted target, other rows or prior
scores. This is teacher forcing: consume the fixed next input even at EOS;
do not claim free generation or 128 independent texts.

Run a separate dense quantized causal forward without KV on each row at
4 GiB host RAM. Then run the physical worker sequentially: WikiText 2 GiB,
Shakespeare 4 GiB, WikiText 4 GiB, Shakespeare 2 GiB; zero swap throughout.
Carry actual GPU KV from the 16-position layerwise prefill through 48
single-position steps. Compare *all* FP32 logits and selected page sets,
not just top-1. Keep the established physical-vs-dense tolerance (max
absolute logit error ≤0.003, max relative row norm ≤0.0001, zero changed
greedy IDs and zero changed page sets; within-set ordering is descriptive).
Require bit-identical scores and selections across host budgets. For the
link to the scored 64-window-batch ref, require both dense and physical
64-target mean NLL within 0.0001 nat/token of that row's archived HARP loss.
Verify packet traffic, actual input histories, scopes, no OOM, quota,
and prefill and continuation separately. Preserve a failed numerical
gate even if the NLL gate passes. No inference about whole-client VRAM,
NAND or latency against llama.cpp from this check.
