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

## Result: 24-layer decoder admitted on both budgets for these two requests

WSL2/ext4, single RTX 4090 GPU 0, driver 610.88, native CUDA 12.9 SM89
and G++12, PyTorch 2.7.1+cu126 oracle. Batch 1, serial certified paired
expert reader, cache cleared between requests, zero swap/OOM. No warm-up
or timing statistic: this is a correctness and traffic pilot. Oracle alone
could see the publisher checkpoint. No publisher shards, reference activations, reference
continuation IDs or oracle logits were mounted in the streaming workers.
The fixed shared bank was resident; experts were fetched according to the
current routes and retained prefix slots. All live KV stayed on the device.

In each arm, 128/128 entire score rows (6,291,456 float32 values), 128/128
first-argmax decisions, both autonomous token histories (96 continuation
IDs) and 3,072/3,072 ordered eight-expert routes matched the independently
quantized publisher implementation. The first 32 positions also matched
the earlier reference. The independent reconstruction accepted every
selected projection, depth, source tier, aligned paired read range, file
byte and H2D count. No other expert appeared in the observed stream.

| Host / tracked device cap (MiB) | Real host / tracked device peak (B) | Paired reads | Expert file bytes | Expert H2D bytes |
|---|---:|---:|---:|---:|
| 224 / 288 | 220,303,360 / 292,184,176 | 21,282 | 31,262,834,688 | 31,220,957,184 |
| 384 / 320 | 273,473,536 / 322,855,024 | 18,648 | 26,227,212,288 | 28,969,205,760 |

The wider cache used 16.11% fewer expert file bytes and 7.21% fewer
expert H2D bytes across both complete requests. File extents are guest
O_DIRECT reads; these are not physical NAND reads, a latency benefit, or
an external-runtime comparison. Tracked device allocation is not the total
GPU memory reported by Windows. Equality to a quantized oracle is not
equivalence to BF16. Two known prompts do not establish language quality.

Registration `bf53bb5`, worker `d421efe`, auditor `5a9a0f5`. WSL
`context32-v1/full64-pilot-v1`. With the [pinned replay](evidence/granite-full64.sha256):
`PYTHONPATH=src:scripts python scripts/audit_granite_full64.py STUDY WORKERS_SHA`.
Mac independently reconstructed the WSL result from raw scores, routes,
logs and I/O, byte-for-byte. Linux 1,231/1,231 Python tests; Mac 1,231
Python cases with 30 platform skips and 15 native tests with 20 explicit
native skips. Next: extend qualification to different prompts; measure
serial vs read-ahead only on an admitted workload, counterbalancing order.
