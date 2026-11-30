# Conventional Granite Q4_K_M under verified file pressure

Registered before converting the existing BF16 GGUF or reading Q4 scores.
No new weights/data; use llama.cpp b6000's unmodified Q4_K_M recipe, two
threads, no importance matrix or tensor overrides, single GPU 0, four
decoder blocks offloaded. This is an external control, not a new HARP-Q
policy. Keep both development panels and both seven-ID histories fixed.

1. Verify the previous BF16 model, quantizer and scorer hashes. Seal the
   resulting GGUF; record parameter types and tensor payload sizes. Compare
   teacher-forced next-token loss on all 4,096 targets/panel with native
   BF16 and existing dynamic HARP-Q. Report paired one-sided 95% upper
   PPL ratios in both directions versus HARP-Q; call quality *equivalent*
   only if both upper bounds are at most 1.01 on **each** panel. Full score
   rows on the two short histories qualify coverage but not equivalence.
2. Compare the same quantized model at two limits: host 6 GiB/no swap +
   640 MiB engine allocations, and host 384 MiB/no swap + 320 MiB engine
   allocations. Four GPU blocks in both; do not change layer count to
   rescue a failed run. Require the weight tensor payload (not padded file
   size) to exceed the **sum** of both limits for the pressure cell.
3. Each measured worker owns first touch of a separately identified, private
   ext4 backing file. Verify file identity, evict experiment data only, use
   mincore to check *zero* resident model pages before the run. No in-worker
   model rehash after eviction. Observe cgroup file/anon, major faults,
   refaults and kernel read bytes, cold startup and warm decode separately.
   Compare all timed scores to the same quantized engine's untimed fixed
   scores. Use separate fresh workers in roomy/tight/tight/roomy order.
   Report each period and do not interpret guest reads as physical NAND.
4. A failed allocation or cgroup OOM is an admission result, not latency.
   If a cell fails, retain its receipts; do not pool it or change thresholds.
   Without a verified HARP-Q worker at the same budgets, no matched-pressure
   HARP-Q win. Do not open the independent Granite panel.

Post-Q4 admission diagnostic registered before running HARP-Q: attempt the
unchanged large frequency placement (not a smaller cache) on the same two
7-ID histories twice at 384/320 MiB and once at 6144/320 MiB to separate
host admission from GPU admission. Cold private shared core, original
O_DIRECT packet reader, no preloaded experts or CPU fallback. Identify the
last completed startup milestone, allocator exception or cgroup OOM kill;
no timing claim unless the full qualification completes and logits match.

## Results

RTX 4090 GPU 0, driver 610.88, WSL2 Linux 6.6.87.2, guest ext4,
Threadripper PRO 9955WX, two llama CPU threads, batch 1, ctx 128. b6000
converted the sealed BF16 on CPU. 242 tensors: 144 Q4_K, 25 Q6_K, 73 F32.
The file is 821,840,768 B; the actual weight tensor payload is 820,105,216 B
(782.11 MiB), above the tight combined 704 MiB limit even before runtime
scratch. No new data, tokenizer, weights or importance matrix. No held-out
Granite data have been accessed here.

| Full-model teacher-forced PPL (lower is better) | A | B |
| --- | ---: | ---: |
| Original native BF16 | 20.7721 | 21.9652 |
| HARP-Q: top-two W8, other active experts W6 | 20.8341 | 22.1495 |
| Conventional llama.cpp Q4_K_M | 24.8866 | 25.7214 |

HARP-Q/Q4 PPL ratios 0.8372 and 0.8611 (upper one-sided paired 95%
0.8523 and 0.8846); HARP won 62/64 and 56/64 windows. Reverse upper
bounds 1.2150 and 1.1940: **not equivalent quality**. These are 4,096
development targets each, not independent generalization evidence.
The methods do not spend equal bits. In the short full-logit probe,
Q4 matched native argmax on 12/14; min centered cosine −0.240, max
KL 9.412 nat. Matching an argmax need not preserve the score vector.
Nothing changes the original HARP-Q vs native quality decision.

| Conventional Q4_K_M, same four GPU blocks | Roomy: RAM 6144 / GPU 640 MiB | Tight: RAM 384 / GPU 320 MiB |
| --- | ---: | ---: |
| Request 1 mean / p95, ms per token | 10.49 / 10.80 | 316.28 / 331.03 |
| Request 2 mean / p95, ms per token | 10.65 / 11.39 | 316.37 / 325.00 |
| Kernel read MiB/token, requests 1 / 2 | 0 / 0 | 374.56 / 376.68 |
| Cold model ready, two processes (s) | 0.751 / 0.466 | 0.579 / 0.631 |
| Cold model start → first synchronized single-ID forward (s) | 0.794 / 0.505 | 0.906 / 0.957 |
| Cgroup file refaults, whole two runs (reported separately) | 0 / 0 | 6,771,492 / 6,767,913 |

Per process: one warm + four measured pairs, KV reset per request, seven
IDs each. Table pools the last three positions; 24 timings/arm/request.
Mean times by process in execution order (request 1 / 2): roomy
10.65/10.95, tight 312.46/314.93, tight 320.10/317.81, roomy 10.32/10.35
ms. All four fixed score dumps matched the untimed Q4 engine byte-for-byte.
Each integrity-checked private model had zero resident pages before native
first touch. Worker file/anon counters, process major faults and read bytes
are archived. Native model load read ~784–785 MiB in every process.
Tight runs then reached the 384 MiB cgroup ceiling and registered >225,000
process major faults each; roomy runs had zero. Sampled file peaks were
~860 MiB roomy vs ~218 MiB tight; anon ~192 MiB in both. Shared system
libraries can still have pages charged elsewhere. Device engine peak
186.92 MiB in every run: GPU **usage** did not change when the allowed
limits changed. No claim about entire GPU VRAM or physical NAND traffic.
Cold time excludes file copy, hashing, cache eviction and allocator probe;
not application launch TTFT. Fourteen IDs are not a serving workload.

### Did HARP-Q run at the same limits?

No. With unchanged large frequency placement, both 384 MiB host attempts
hit exactly 402,653,184 bytes and the kernel killed processes in their
scope. Last marker: ML runtime imported, before the GPU cap probe finished.
The default systemd OOM policy also stopped the supervisor; we preserved
the original attempts, checking the exact unit's independent
`Result=oom-kill`, limit, no-swap, peak, and terminal state from outside.
At 6 GiB host / 320 MiB GPU the cap probe succeeded. The real inference
worker then raised a CUDA allocation error (20 MiB requested, 306 MiB
reserved, >22 GiB device free). No score or latency imputed for any failed
HARP-Q worker.

The authenticated shared weights alone are 241.60 MiB; end-of-request GPU
expert slot payloads on the existing two traces are 114.56/112.13 MiB.
Their sums **356.16/353.72 MiB exceed 320 MiB before KV, activations,
temporary dequantization, or workspace**. Merely rewriting the identical
placement in C++ cannot fit it. Conversely, decreasing GPU slots alone
does not remedy the observed host startup OOM. These are limits of this
worker and placement, not a lower bound for progressive quantization.

**Decision.** Keep conventional Q4 as the low-memory admissions control,
not a quality-matched speed opponent. Qualify a higher-precision conventional
control on the same development IDs before comparing quality-matched speed.
For HARP-Q, gate a smaller native host runtime *and* revised shared/retained
weight residency on two complete, reference-matching short histories at
384/320 MiB before collecting any latency. Do not conflate a roomy HARP-Q
latency with a tight Q4 latency, or blame every changed millisecond on SSD.

### Replay

Archive `GX=progressive-1/external-granite-v1/q4-pressure-v1` relative to
the Granite root; [SHA-256 ledger](evidence/granite-q4-pressure.sha256).
Raw weights and scores live outside Git. Compile the existing native
Granite control plus its process-local allocator guard with
`-DHARPQ_PRESSURE_CLOCK -DHARPQ_GRANITE_CAP -DHARPQ_GRANITE_CAP_MIB=320`
(also 640), C++17, `-O3 -Wl,--export-dynamic`, the pinned llama/ggml
libraries, CUDA 12 runtime/driver and libdl. No system-wide interposition.
The three audits reproduced byte-for-byte from receipts on Mac and WSL:

```sh
export PYTHONPATH=src:scripts
python scripts/audit_granite_q4.py quality "$GX"
python scripts/audit_granite_q4.py clock "$GX" "$P0" "$P1" "$P2" "$P3"
python scripts/audit_granite_q4.py admission "$GX" "$A0" "$A1" "$A2"
```
