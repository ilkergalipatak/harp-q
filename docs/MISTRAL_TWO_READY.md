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

### Numerical qualification history

Preserve the original `two-ready-v1` failure (worker `2ca36de`, four
finished scopes). Both serial runs matched the historical scores exactly.
With two active lanes all prefill scores, generated IDs and ranked pages
still matched, but WikiText/Shakespeare had 406,833 / 408,172 different
FP32 score words at 2 GiB. The discrepancies began at the first
single-position continuation. No independent clock was opened for v1.
An isolated test of the very first trained RMSNorm on the actual raw
embedding rows found one changed variance but **zero** changed normalized
values; it was not the first divergent output.

Worker `d27e446` keeps the original per-request RMSNorm reduction shape:
projections still share their one packed acquisition. On the first paired
decode call the diagnostic evaluates both normalized outputs on the *same*
incoming activation at all 65 trained norms. It is absent on the clock.
At 2 GiB the first differing local output is layer 3's input norm:
3,354 FP32 entries differ, maximum 3.815e−6. Restoring the original
arithmetic yields zero changed scores/ranks on both complete histories.
No precision, quality threshold, prompt or cache budget was changed.

### Qualification: same mathematics with fewer mandatory reads

At **both** host budgets all 31 evaluated positions per lane (16 prompt
+ 15 self-fed calls), 32,000 score words per position, all 32 ordered page
selections per position, and 16 emitted IDs per lane match independent
`free16-v1` exactly. The two caps and duplicate arms are not new prompts.
15/65 norms had a different local B2 output on the diagnostic step;
both lane orders locate the first at the same block 3 input norm.
No KV leaves the GPU. Compressed packet ceilings are unchanged. Paired
peak Torch reservation was 1,738,539,008 B vs 1,734,344,704 B serial
(+4 MiB of workspace, **not** a claim of identical total WDDM VRAM).

| Host cap | Serial file B | Paired file B | Serial H2D B | Paired H2D B |
| --- | ---: | ---: | ---: | ---: |
| 2 GiB | 114,562,940,928 | 59,948,908,544 | 124,631,629,824 | 64,762,134,528 |
| 4 GiB | 59,441,135,616 | 33,277,067,264 | 124,631,629,824 | 64,762,134,528 |

Totals are for two complete requests, not per token. With 32 instead of
16 mandatory traversals, the serial comparator still retains all eligible
weights between its two requests. Both arms paid the same optional and
embedding bytes. Linux process read counters matched the requested bytes;
H2D is submitted payload, not measured PCIe bus transactions.

### Reproduction

Use the isolated `free16` launcher and the two registered panel paths as
in [autonomous generation](MISTRAL_AUTONOMOUS_GENERATION_PLAN.md). Add
`--two-ready qualify` for a fresh study; in another fresh directory add
`--two-ready clock --pair-gate QUAL_RESULT QUAL_SHA`. The clock gate must
pass *before* launching; do not reuse v1. For each run seal a ledger with
`sha256sum g*/{scope-start,scope-end,result,stream}.json`.

```sh
PYTHONPATH=src:scripts python scripts/audit_two_ready.py "$ROOT" "$ROOT/two-ready-v2" "$QUAL_LEDGER"
PYTHONPATH=src:scripts python scripts/audit_two_ready.py "$ROOT" "$ROOT/two-ready-v2/clock-v1" "$CLOCK_LEDGER" --gate "$QUAL_SHA"
```

The worker receives only the two 16-ID prompts. The clock starts when
the ready model emits READY (excludes process and model setup). The
supervisor timestamps every token; the two lanes' first tokens are
reported after the joint forward and share its waiting time. No
throughput inference from the four qualification scopes.

### Independent clock: higher aggregate throughput, slower ongoing token cadence

All eight measured scopes passed the identical-output and actual-I/O
checks. WSL2/ext4, RTX 4090 GPU 0, driver 610.88, same compressed Mistral
checkpoint, Torch eager FP32 activations, no swap, GPU allocator ceiling
1,728 MiB. Model ready, batch of **two independent ready requests** vs
two requests served serially (both ready at start), 16 prompt + 16
generated tokens per request, no unreported warm-up: the first prompt
traversal loads cold packets, subsequent traversals retain admitted slots.
Two temporal repeats with opposite request orders. These are fully
instrumented service clocks, not an external serving-engine benchmark.

| Host cap | Aggregate token/s serial → paired | Ratio by request order | Mean first-token s serial → paired | Mean completion s serial → paired | Mean / p95 inter-token s serial → paired |
| --- | ---: | --- | --- | --- | --- |
| 2 GiB | 0.464 → 0.765 (1.650×) | 1.633× / 1.667× | 25.49 → 11.63 | 53.23 → 41.80 | 1.850 / 2.002 → 2.012 / 2.187 |
| 4 GiB | 0.530 → 0.826 (1.559×) | 1.574× / 1.544× | 23.47 → 12.69 | 46.93 → 38.75 | 1.564 / 1.719 → 1.737 / 1.915 |

At 2 GiB serial request #1/#2 saw first tokens at 9.82/41.15 s vs
11.63/11.63 s paired. At 4 GiB the same comparison is 10.06/36.88 s
vs 12.69/12.69 s. Pairing lowered queue wait, not every individual's
latency. File traffic fell **47.67% / 44.02%**; H2D fell **48.04%**.
No assertion about arbitrary arrivals, single-user acceleration, the
external Q4 quality gate or journal readiness.

Worker `d27e446`; final report `clock-v1/clock-final.json`. The first
report `result.json` used misleading `_ns` keys for two service-position
summaries already converted to seconds. Auditor `71f8777` changes **only**
those labels; raw parent ns, all values and decisions are unchanged.
Mac's corrected clock, qualification and original failure reports each
matched WSL byte-for-byte. [Artifact checksums](evidence/mistral-two-ready.sha256).
