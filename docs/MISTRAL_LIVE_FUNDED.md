# W6/23 live, closed-loop correctness gate

Frozen before live measurements. Use the already sealed Mistral-v0.1 banks on
WSL GPU 0. Feed only the first 16 development token IDs (rows 0 and 32); after
prefill, feed back the model's own argmax until four new tokens are emitted.
Process one position at a time, including prefill, so no union larger than 23
joint extents per layer can be staged. No prompt continuations, routing trace,
witness activations, source checkpoint or full-precision FFN in the live view.
Keep all 32 KV pairs on GPU. The status is a functional gate, not a Q4, TTFT or
throughput win. Mandatory files fail closed; missing/invalid optional joints
degrade both up and down to the authenticated base.

Compare both host scopes (4/2 GiB, no swap), then use an independently
decompressed layer-major CUDA oracle on precisely the consumed histories.
Require finite outputs, exact generated IDs, relative L2 error per vocabulary
vector ≤0.005, and mean/max absolute next-consumed-token NLL difference
≤0.03/0.15 nat. Report route differences, even for near-ties. Report prefill,
decode, setup and actual guest reads separately; guest O_DIRECT bytes are not
physical Windows NVMe bytes. Do not retune thresholds after a failed run.
