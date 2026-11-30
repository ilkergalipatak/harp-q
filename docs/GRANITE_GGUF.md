# Granite: conventional partially offloaded BF16 baseline

Registered before looking at llama.cpp model scores or timing. Use only the
existing publisher Granite-3.1-1B-A400M-Base shards, GPU 0, llama.cpp b6000
(`4762ad7316dcdec20016ab5985fb46a27902204d`), and the already used
development panels and 2×7 fixed prompt/decode histories. No new weights,
test panel, tokenizer substitution, or HARP-Q policy change.

1. BF16 GGUF must reconstruct **every original BF16 bit** at the pinned
   publisher tensor/slice boundaries. Account for split gate/up experts,
   RoPE Q/K row permutations, exact BF16→F32 promotions, tied output head,
   router/scale metadata, 24 layers, 32 experts/top 8 and 49,152 outputs.
2. Test full GPU and four GPU decoder layers (remaining layers in host
   memory), two CPU threads, 6 GiB no-swap host cgroup. For each, compare
   all 14 full score vectors with original HF BF16 on identical IDs;
   require min per-position centered cosine >=0.98, max forward KL <=0.05
   nat, >=12/14 top-1 matches and no change for a native top-2 gap >=1
   logit. These are cross-engine tolerances, not bitwise equality.
   Compare next-token PPL on all 4,096 targets in each existing development
   panel: require ratio in [1/1.01,1.01] per panel vs native BF16.
   Report top-1 agreement separately. No picking a better backend/panel
   after scores. Distinguish a mismatch from a failed transfer or scorer.
3. Only on passing both parity controls, compare four-layer partial
   offload with the large-cache HARP-Q path on the same 2×7 histories.
   Each arm gets two fresh processes, balanced ABBA order, one unmeasured
   then four measured pairs per process. Reset KV and HARP payloads at
   each request. Score last three positions, synchronized end-to-end
   forwards; exclude output logging and startup. Check every timed logit
   against that arm's untimed reference. Report per-request mean/p95,
   24 observations per arm. A 10% speed win requires **both** metrics on
   both requests. Both workers need 6 GiB no-swap and an independently
   witnessed 640 MiB engine-allocation ceiling for a *matched-cap* claim.
   A four-layer request, predicted sizes, log lines or available VRAM
   alone do not prove enforcement. If a gate fails do not present a
   matched latency winner. Preserve failed runs.
