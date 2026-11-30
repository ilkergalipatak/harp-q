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

### Follow-up diagnostic registered after the matched timing comparison

Replay the *observed* large-cache HARP-Q stage-file sequence for those
same histories on guest ext4, including first touches. This is **storage
only**: no weights may execute, no GPU, hash, staging or decode inside the
clock. Pre-verify the unique selected stage files against the pinned
manifest. Use O_DIRECT, open/fstat/read/close, one private aligned buffer
per reader; compare serial with up to eight independent routed experts
within the current projection. Keep each expert's stage order and wait
before advancing to the next projection. Four fresh processes in 1/8/8/1
order; one warm then four measured request pairs each. Match per-token
kernel read bytes and stage counts exactly. Compare each request's
post-prompt mean with the complete external engine and the HARP-Q
forward, without treating read-only timings as a serving speedup or a
universal lower bound. No routing oracle or checksum bypass in inference.

## Results: model parity passed; HARP-Q lost the latency comparison

Granite-3.1-1B-A400M-Base, RTX 4090 GPU 0, WSL2 guest ext4, driver
610.88, torch 2.7.1+cu126. Only already approved/local artifacts were used.
From 242 GGUF tensors, the independent verifier reconstructed all 218
original tensors (1,334,625,280 BF16 values, 1,706 pinned range digests)
without access to the source shards. Both llama.cpp placements reproduced
all 14 native top-1 choices on the two fixed histories. The minimum
centered cosine / largest forward KL were 0.99347 / 0.03645 nat (25/25
offload units) and 0.99302 / 0.03814 (4/25: 4 decoder blocks on GPU,
20 on CPU). The output unit counts toward 25, not toward the 24 blocks.

| BF16 engine on development (4,096 targets per panel) | Panel A PPL | Panel B PPL |
| --- | ---: | ---: |
| Native HF reference | 20.77213 | 21.96519 |
| llama.cpp, either placement | 20.78888 (+0.081%) | 22.00426 (+0.178%) |

Teacher-forced target/prediction/loss records were byte-identical across
the two placements (not two independent datasets). Top-1 agreement with
native was 3,946/4,096 and 3,948/4,096. These controls qualify the external
engine; they are **not** new evidence that HARP-Q meets the native BF16
quality margin. The selective HARP-Q policy's upper gap on panel B remains
+1.139% against the registered native reference. A supplemental comparison
against the slightly worse external BF16 gives upper gaps +0.706% and
+0.957%; do not switch reference after seeing the result.

| Warm decode, ms/token (mean / p95) | Request 1 | Request 2 |
| --- | ---: | ---: |
| llama.cpp BF16, four GPU blocks | 21.16 / 23.76 | 20.62 / 21.18 |
| HARP-Q, top-two W8 / other active W6, large frequency cache | 487.38 / 531.38 | 484.92 / 546.39 |
| HARP-Q / llama.cpp (mean) | 23.03× | 23.52× |

Batch 1, two recorded seven-ID histories, fixed IDs (not free generation);
last three positions, 24 samples/arm/request, no throughput or long-context
claim. Each arm used a separate 6 GiB no-swap scope. Both engines had a
640 MiB **engine allocator** ceiling, not an entire-device VRAM quota.
The pinned ggml libraries are unmodified. A guard linked only into the
clock executable accounted for the three device allocation APIs imported
by that backend; virtual-memory allocations were conservatively charged
until exit. The cap admitted the 4-block model with identical fixed
scores; it rejected full offload with no scores. Simultaneous 400+241 MiB
and 641 MiB VMM probes were denied. Peak engine charges were 517.78 MiB
(external) and 542 MiB (HARP reserved). Unlike fully resident GPU BF16,
the external engine **ran** under this cap.

No global page-cache flush. The external engine could retain warm mapped
weights in RAM; HARP reset its expert cache per request. The ~2.67 GB
BF16 file fits the host limit. Cgroup peaks are not total physical memory:
existing mapped pages can be charged to another scope. This comparison
applies when the host can supply warm weights; it does not establish a
winner when model weights exceed RAM and VRAM together.

## Storage-only diagnosis

All 4,496 unique stage files in the trace were checked before each clock.
All **280 token receipts** (including warm-up and prompt) matched the real
inference trace in direct-read bytes and open count. These are guest
kernel read bytes, not a physical SSD/NAND counter. Statistics below use
the same decode positions as the engine comparison.

| Per decode token | Request 1 | Request 2 |
| --- | ---: | ---: |
| Stage files opened; MiB read (mean) | 692; 160.69 | 654; 151.78 |
| Serial read only, ms (mean / p95) | 157.66 / 162.98 | 147.69 / 168.66 |
| Up to eight readers, ms (mean / p95) | 82.09 / 93.78 | 78.82 / 90.91 |
| Parallel read only / complete llama.cpp mean | 3.88× | 3.82× |

Independent reads overlapped and mean read time fell 47.9% and 46.6%.
This **does not speed up the inference binary**: nothing was decoded or
transferred. Separate read-only and full-engine clocks cannot be subtracted
to attribute the remaining time to a specific function. The present file
traffic by itself is expensive; thread count alone does not close the gap.

**Next discriminating test.** Use a conventional quantized offload control
at comparable quality. Include a working set that exceeds both available
tiers combined. Use experiment-owned backing files, check cold residency
with mincore before first touch in the timed cgroup, and report file/anon
charges, major faults, read bytes, startup and warm decode separately.
For HARP-Q, test fewer bytes or larger authenticated extents at unchanged
routes, dependency chains, logits and memory limits. Do not open the
held-out quality panel, lower a threshold or claim a paper-level speed win.

### Reproduction / provenance

WSL archive: `progressive-1/external-granite-v1/bf16-offload-v1/`.
[SHA-256 ledger](evidence/granite-gguf.sha256) covers the model identity,
receipts and score/clock summaries, not model redistribution. Run the
following from the source checkout with the processed evidence tree laid
out as on WSL. `GX` is the archive above and `PR` its grandparent;
`PYTHONPATH=src:scripts`. Use the pins in ledger order.

```sh
python scripts/audit_granite_external.py "$GX" "$EXE_PIN" "$L25_PIN" "$L4_PIN"
python scripts/audit_granite_external_clock.py "$GX" "$ADMISSION_PIN" "$T0" "$T1" "$T2" "$T3"
python scripts/audit_granite_read_floor.py "$GX/read-floor-v1" "$PR/rtn-cache-v1/frequency4/result.json" "$GX/clock.json" "$P0" "$P1" "$P2" "$P3"
```

The clock and storage summaries reproduced byte-for-byte on Mac from WSL
receipts. In the BF16 parity audit all discrete fields matched; 8/76
floating-point fields differed by at most 2.23e-16. Mac results are
independent auditing, not GPU timing.
