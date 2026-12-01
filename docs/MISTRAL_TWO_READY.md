# Two ready requests, one mandatory acquisition

Prospective systems pilot on WSL2 RTX 4090 GPU 0. Use only the original
two registered free16 prompts (WikiText and Shakespeare, row 128);
deliver 16 prompt IDs per request, never any future ID or prior output.
Each generates autoregressively up to 16 tokens, stopping separately at
EOS. Do not count this systems pair as an independent quality panel.

Compare one warm model serving two serial requests with a paired
traversal serving both ready requests per projection. Both begin with
empty packet caches and KV, but **do not flush** mandatory caches between
serial requests. Each lane owns its GPU KV, reads its own embedding row
and selects/verifies its own optional packets. Reuse one acquired mandatory
matrix only until the ready lanes finish it. Keep original packet placement,
zero-swap 2/4 GiB scopes, Torch allocation ceiling, arithmetic prefixes,
GPU mask, one stream and 8 CPU threads; no added weight cache.

First qualify four scopes in order: 2 GiB serial / paired (Wiki then play),
4 GiB paired / serial (play then Wiki). Compare every emitted token,
FP32 score bit, and ordered optional page to each lane's original isolated
free16 run. Reconcile 224 mandatory acquisitions per traversal and every
optional/embedding byte to observed reads; inspect KV separation and growth.
Any mismatch blocks speed claims. Preserve failed arms; do not replace
prompts or weaken the equality gate.

After qualification only: rerun both service policies in an independent
ABBA order at each cap (reverse the lane order in the second half).
Both requests are available at READY; include queue wait in each request's
first-token and completion latency. Count total generated tokens over the
pair's makespan for throughput; parent timestamps for all arrivals. Report
steady inter-token intervals separately. Two prompts are not a publishable
latency distribution, nor is the Torch ceiling total device VRAM.
