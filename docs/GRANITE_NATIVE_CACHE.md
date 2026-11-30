# Granite: exact prefix reuse inside the native 384/320 MiB decoder

Registered before native measurements. Use the same native always-refine
model, GPU 0, two seven-ID histories, initial empty KV, and existing
development-B frequency and seeded rankings as the earlier
[PyTorch placement](GRANITE_RTN_CACHE.md). No new data, training, weights,
precision decisions, or held-out evaluation. The [reset-only policy](GRANITE_RESET.md)
is not a control. Fresh 384 MiB host/no-swap scope and 320 MiB engine guard.

Qualify zero, frequency (two GPU and four RAM experts per layer), and
capacity-matched seeded placement. Slots are filled **only on demand** and
cleared at each request. Retain only the first three authenticated stages
of each projection, never the fourth stage or a hydrated matrix. Compare all
full-vocabulary scores, ordered routes, per-projection prior tier, file and
H2D bytes, actual retained payload and guest read counters to sealed
independent evidence. Each request must use less file and H2D traffic than
both controls before timing. Report full startup exclusion and direct
guest-file vs physical SSD distinction.

If qualified, run four sequential, fresh workers in zero/frequency/frequency/zero
order. In each, one untimed pair then four measured pairs; alternate request
order. Clear expert slots and KV even for immediately repeated requests.
Audit every forward; include synchronous score copy, packet verification,
all copies/compute and identical trace emission in the native token clock;
exclude checkpoint startup. Time the final three steps only for decode,
24 samples per request per arm. Require at least 10% lower pooled mean
**and** p95 on each request and both frequency period means below both zero
period means. No inference about production p95, other GPUs, external
engines, or quality on new text.
