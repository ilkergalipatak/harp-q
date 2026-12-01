# Layer-at-a-time Marian source encoding

Unlike an autoregressive decoder, the six encoder blocks are needed only
once per source sentence. Test actual lossless FP32 movement first, not a
new quantizer, selector or faster translation claim. Existing WSL assets
only. Use every source in the 12 authored test pairs in original order,
no WMT or German target as input. Batch 1, no inter-sentence weight cache,
4 GiB host, zero swap, isolated GPU 0. Compare two fresh processes:
all original encoder layers resident vs one reusable GPU weight arena.
Keep token and positional embeddings resident in both. The candidate
receives no original checkpoint or resident encoder block file.

Build six 4096-aligned block records from the sealed FP32 core. Authenticate
each entire record (SHA-256 and CRC32C), read O_DIRECT to pinned RAM, and
send only its actual parameter bytes to one reusable GPU slot. No read or
update of decoder weights/KV. For **each** source require equality of all
FP32 hidden-state words after each of the six encoder blocks and the final
output versus the resident GPU implementation. Reconcile exactly six
ordered file reads and H2D payloads per sentence; reject leaked original
weights, OOM, or extra GPU parameter copies. Use the same token IDs and
model config, no tunable subsets. Advance to full translation only if
all checks pass and peak PyTorch allocated memory for this encoder-only
workload falls by at least 48 MiB. Report requested/guest file bytes,
H2D and both allocator peaks, not device-wide VRAM or decode latency.
