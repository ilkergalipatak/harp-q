# Mistral: prompt-only qualification of the eight-page candidate

Freeze before running. The [host admission](MISTRAL_MICRO_HOST_ADMISSION.md)
used matched histories, not free generation. Give each fresh child **only**
the first 16 IDs of row 0 of the same WikiText or Shakespeare panel over
stdin. Do not mount either panel, reference scores, continuations or prior
results inside the child. Generate four greedy tokens or stop at EOS (2).
Emit READY and each TOKEN on stdout; an independent parent records their
arrival before the next emission. No teacher IDs after the prompt.

Use one GPU 0 at a time. Dense quantized control for each prompt: original
unpermuted matrices, compute each growing history independently, no physical
worker predictions. Physical order: 2 GiB WikiText, 4 GiB Shakespeare,
4 GiB WikiText, 2 GiB Shakespeare, no swap. Same package, eight-page policy,
QD64, inputs streamed by row, 1,008 MiB GPU slots and 1,728 MiB torch ceiling
as the preceding study. Active KV stays on GPU. Prefill intentionally advances
one position at a time; this qualifies an actual request and its causal order,
not competitive prefill throughput.

Require correct live events/EOS, full-score parity (max abs ≤0.003,
max row relative L2 ≤0.0001), same greedy choices and same selected page
sets at every position, and bit-identical outputs across host budgets. Verify
all per-position packed file and H2D bills, including cold reads. Preserve
failed scopes and the original inputs; do not retune or replace prompts.
This is not an external race, hard whole-client GPU cap or language-quality
study. A live TTFT observation here is not a publication latency estimate.

## Replay or reproduce

On the original WSL host use the GPU 0 UUID, eight Torch/OMP threads,
`OPENBLAS_NUM_THREADS=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` and offline
mode. In a **fresh** study directory put the worker's tracked source in
`src/`, plus the previously sealed `rows.sha` and `leaf-queue.so`. From
that source tree run:

```sh
python scripts/launch_qcompact.py prompt-wire "$ROOT" "$STUDY" "$SWAP" "$LANG_STUDY" \
    "$ANCHOR/packs" "$SHARED" "$CRC_LIB" "$FUSED_LIB"
```

The launcher reads the pinned panel only in the outer process; its two real
panel paths must be absent inside each sandbox. Each child sees only its own
writable output. Hash the four JSON receipts (scope start/end, worker result,
parent stream) per job relative to the study directory. Each result pins
its full score and page archive. Run the offline audit on either platform:

```sh
PYTHONPATH=src:scripts python scripts/audit_micro_wire.py "$STUDY" "$SWAP" \
    "$MICRO_HOST/result.json" "$STUDY/receipts.sha256"
```

## Result: prompt-only correctness passed; serial prefill is expensive

WSL2/ext4, RTX 4090 GPU 0, driver 610.88, torch 2.7.1+cu126. Six fresh
scopes finished without swap or OOM, worker `db2ed49`. The two dense
controls generated different continuations from one another: WikiText
`1067,28725,693,4226`; Shakespeare `28725,315,622,1388`. Both
physical host budgets reproduced **each of those four-token continuations**.
The parent observed every emission live. At each budget all 38 full
32,000-score rows and 1,216 layer/page sets matched the dense quantized
reference at the declared tolerances (worst absolute error 0.00024701,
relative L2 0.000013414, both rounded up). One within-set ordering on
Shakespeare differed. Across physical budgets every score bit and ordered
page ID was identical. The same two prompts are repeated across budgets,
not four independent tests. No comparison to original BF16 quality here.

| Host cap | Time to first token, WikiText / Shakespeare | Range across six live continuation intervals | Weight file bytes over the 16 input positions | Weight H2D bytes over the 16 input positions |
| --- | ---: | ---: | ---: | ---: |
| 2 GiB | 38.51 / 39.19 s | 1.69–1.89 s | 57,102,696,448 | 61,915,922,432 |
| 4 GiB | 27.51 / 32.78 s | 0.97–1.37 s | 30,430,855,168 | 61,915,922,432 |

Single run per prompt and budget, no extra warm-up, no private-file cold
start claim. TTFT starts at parent launch (including model startup). Guest
process read bytes equalled the framed file total over these 16 positions;
not NAND traffic. Physical host peaks: 2,015,580,160–2,039,894,016 B at
2 GiB, 3,749,134,336–3,751,440,384 B at 4 GiB. Torch reserved peak
1,717,567,488 B at both; not a whole-client GPU cap.

**What to change next.** `scripts/bill_micro_prefill.py` replays the same
receipts and prices two deliberately **unmeasured** schedules. Acquiring each
mandatory projection once per 16-token prompt, with **unchanged per-position
optional page reads and every embedding row still charged**, would cost
5,902,041,088 file B and 5,788,270,592 H2D B rather than the serial totals
above. Deduplicating optional pages as well would lower file bytes to
5.209 GB (WikiText) or 5.198 GB (Shakespeare), but the largest per-layer
unions contain 3,040 or 2,832 pages, versus the existing 472-page slot.
First try the mandatory-only change and keep the small optional staging
buffer. It requires a causal layerwise prefill implementation and a parity
and budget check; none of these byte projections is a measured speedup.

**Provenance.** WSL archive `qconfirm.935ocF/micro-wire-v1`. The first
offline auditor rejected a five-field runtime policy tuple compared to four
expected values. The corrected auditor (`bedeba5`) independently enforces
both eight pages and eight threads; the sealed raw evidence, original
thresholds and all six worker processes were unchanged. `replayed.json`
and `prefill.json` are byte-identical across WSL and Mac. The
[ledger](evidence/mistral-micro-wire.sha256) pins all 24 receipts, their
manifest, and both reports. Linux: 1,058 tests passed; Mac: same suite
with 27 explicit platform skips and CPU-native checks passed.
