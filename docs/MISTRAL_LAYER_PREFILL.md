# Mistral admission: a single pass through mandatory weights for 16 prompt IDs

Frozen before the GPU run. Use the same frozen model, maps, 16-ID prompt
pair, four greedy emissions or EOS, slot budgets and visibility rules as
[serial prompt-only qualification](MISTRAL_MICRO_WIRE.md). Four fresh
WSL GPU 0 scopes in order 2 GiB WikiText, 4 GiB Shakespeare, 4 GiB
WikiText, 2 GiB Shakespeare, swap disabled. No serial/dense archives,
full text or continuations mounted in the child.

Run causal attention over the prompt with GPU KV. Visit each of the 224
mandatory projections once; apply its compressed bytes to all positions.
In each up projection independently rank and read 472 pages per position
using the same authenticated QD64 reader and existing one-position staging.
No union, dense matrix materialization or new weight slots. After first
emission use the existing single-token path and the same KV. Record actual
history, queue, row, cgroup and parent-observed emissions.

Require at both host caps: all prompt and continuation logits within the
existing 0.003 absolute / 0.0001 row relative-L2 limits, unchanged greedy
IDs and selected page sets vs both original physical and independent dense
controls; exact across new host budgets. Match the sealed **5,902,041,088
file B and 5,788,270,592 H2D B** prediction for prefill, and the serial
warm bill in decode. Never treat a memory kill, missing proof or mismatch
as a pass. Compare single-pair first-token times descriptively; a latency
claim needs fresh counterbalanced repeated pairs. Not an external clock.
