# Mistral: isolate inherited KV at the first high token

Development mechanism experiment, not a new quality confirmation. Use the
same 64 calibration histories and their original observed IDs. At decode
step 3 (input position 18, predict ID 19), completely cross preceding
precision (L/H) with current precision (L/H). Generate each history in
the same worker, same batch of eight, from empty GPU KV: prefill 16 IDs,
then consume IDs 16 and 17. L and H mean the *already sealed* all-middle
and even-layer terminal policies, not BF16. Do not change quantization.

- Give both high queries the identical first-use budget, including real
  terminal reads: evict any diagnostic high-prefix weight cache before
  the fork. Charge the earlier high fill separately. No KV spill to disk.
- Copy K and V on GPU, check their incoming hashes and immutability.
  Besides LL, LH, HL, HH (history, current), query H on high K/low V
  and low K/high V. These last two are counterfactuals, not deployable
  inference policies. No cache transplant across different input IDs.
- For LH and HH only, continue on the same IDs with high at steps 4–6
  and low at 7–8. Require exact agreement of LH outputs, KV and NLL
  with the pinned mixed-history receipt at all steps. Require homogeneous
  controls to agree with independent graphs within 0.004 per target
  logit and log normalizer. Pin the original inputs and compact references.
- Primary: paired per-history NLL difference LH − HH at step 3
  (positive favors high history). Report point, two-sided 95% paired
  percentile bootstrap, 10,000 whole histories, seed 620742, halves and
  strict win count. An interval crossing zero is inconclusive about
  direction, even when the score vectors differ bitwise. Secondary:
  current-weight and interaction contrasts, K-only/V-only contrasts
  and the four high predictions combined. Decompose the signed LH −
  external Q4 difference on identical positions; do not turn it into an
  attribution percentage or reuse it as a new quality gate.
- Guard both source mounts, the actual guest reads, physical UUID and
  host/device ceilings. Report scores separately from any timing result.
  Use only the existing first-use artifacts; no data or model download.

### Separate favorable-to-residency deployment sanity check

After the intervention releases GPU 0, run the already pinned b6000
llama.cpp history profiler on its original Q4_K_M GGUF. Use 33/33 GPU
layers, batch one, 4 GiB host cgroup/no swap; **no equal total GPU cap
or cold page-cache claim**. Frozen clock rows 16–19, forward and reverse
order in fresh model processes. The original executable consumes 64 IDs
and returns every vocabulary row. Compare only the same 16-ID prefill
and first eight single-ID decode positions as the existing HARP clock.
Report both rounds' pooled decode median and p95; audit all returned
logits finite and each row's full score file identical between rounds.
No model-open, TTFT or full-request speed ratio: native times cover
decode/sync and CPU-accessible scores, not the HARP instrumentation or
argmax in exactly the same locations. The HARP clock is historical, not
interleaved with these processes. This is an achievable hardware
baseline, not a new frontier point or a replacement for the KV study.

### Follow-up: high precision with zero retained terminal bytes

Test a distinct physical design, not another attempt to pass the failed
nine-position mixed-quality screen: decouple **using** an even-layer
terminal from **retaining** it. At zero quota HARP reads the verified
parent/middle pair, verifies its terminal, uses one 960 KiB group on
GPU and does not retain it for the next forward. At 210 MiB keep the
existing first-use cache. The compact twin always executes its original
high endpoint too, fetching whole uncached groups and retaining only
at the same budget. No new weights or change to the high matrices.
Use the repeat panel 0–3 (warmup 4) solely as a reproducible clock:
0 → 210 → 0 MiB, fresh AB/BA scopes. Require **all** 54 logit and KV
hash pairs to reproduce the earlier *constant-high* worker. With no
retention the expected HARP bill is 1,806 MiB/672 calls per forward;
the twin pays 1,806 MiB/448. Whole-request bills: both 15,624 MiB,
HARP 5,376 calls, twin 3,882. Budget change itself must do no I/O;
re-reading is fully charged. Record real allocator peaks including
temporary staging. Same >5%, ≥3/4 and non-worse p95 criteria versus
the streamed twin; one panel is not a replicated superiority result.
Missing/corrupt required data for this high endpoint must not silently
qualify as high. This diagnostic does not change the fallback runtime.

## Observed results: WSL2, physical RTX 4090 GPU 0

Mistral-7B-v0.1, single board, NVIDIA driver 610.88, Torch 2.7.1+cu126
for the HARP graphs. No download or use of another GPU. Same WSL virtual
disk and direct guest-read accounting as [the first-use clock](MISTRAL_FIRST_USE_ADMISSION.md);
these are not physical NAND measurements. All HARP workers used a
4 GiB/no-swap host cgroup and a 16 GiB Torch allocator ceiling. No OOM.

### 1. History versus current precision

The 176 full-model batch forwards completed. All 72 archived mixed-path
logit and full-KV digest pairs and their 576 observed-token losses
reproduced. In particular, changing preceding precision cost 210 MiB
extra **per batch stem**, not per history: 4,998 vs 4,788 MiB for the
three stem forwards. Both first high queries then paid 1,806 MiB and
672 direct calls: neither inherited free high-weight cache. Peak device
reservation 14,889,779,200 B; host peak 1,080,590,336 B.

| Paired NLL contrast (nats per prediction; 64 histories) | Mean | Two-sided 95% interval |
|---|---:|---:|
| First high prediction: low history minus high history (primary) | +0.01813 | [−0.00142, +0.03821] |
| Current low minus high weights, with the same low history | +0.01293 | [−0.00676, +0.03511] |
| Replace only past K with high K, current weights high | +0.00245 | [−0.00300, +0.00854] |
| Replace only past V with high V, current weights high | +0.01631 | [−0.00127, +0.03428] |
| Four high predictions: low history minus high history | +0.01009 | [+0.00075, +0.01928] |
| Same four: high history and current high minus native Q4 | +0.02094 | [+0.00151, +0.04081] |
| Same four: low history and current high minus native Q4 | +0.03103 | [+0.01118, +0.05192] |

The primary favors high history on 37/64 histories; both halves are
positive (+0.01113 / +0.02514), but its interval includes zero. The
larger V-only point estimate does **not** establish that V caused the
gap. Over four high predictions the inherited and remaining differences
are both visible on this development panel. Even perfect reproduction
of the high policy would not remove all of its gap to Q4 here. The two
later low predictions do not resolve a continuing effect (−0.00316;
interval −0.01700 to +0.01136). No new held-out quality claim.

### 2. When the entire compressed model fits

The original llama.cpp b6000 Q4_K_M control offloaded 33/33 layers in
all eight fresh processes. All 64 × 32,000 logits per process were
finite; both rounds' raw outputs matched byte-for-byte for each prompt.
For the eight registered decode positions per prompt, pooled medians
were **6.26 / 6.30 ms** and p95 **27.24 / 27.32 ms** (32 intervals per
round). Peak **sampled** total board use was 4,630 MiB (250 ms poll);
peak host cgroup 876,220,416 B. The original GGUF is 4,368,439,488 B.
The prior streamed HARP clock on the corresponding rows was roughly
1,555 ms median. Fully resident native Q4 is the practical choice on
this 24 GiB board when it fits. Different clock boundaries and no equal
GPU cap: do not report an exact cross-engine speed ratio.

### 3. High precision without retaining terminal packets

| Same four measured requests, batch one | HARP | Materialized streamed twin |
|---|---:|---:|
| Charged request median (16-token prefill + 8 decode) | 16.581 s | 20.705 s |
| Decode median / p95 | 1,715 / 2,301 ms | 2,336 / 2,418 ms |
| Guest reads per request | 15,624 MiB | 15,624 MiB |
| Direct calls per request | 5,376 | 3,882 |

HARP used 19.92% less request time (4/4) and had 4.83% lower decode
p95 versus the streamed twin, **one repeat panel only**. Both arms
matched each other and their archived constant-high score/KV signatures
at all 54 audited positions (including warmups). Extra HARP reads
versus the prior mixed route: **1,050 MiB per request**. The peak Torch
reservation was 14,734,589,952 B for both; the 0 → 210 → 0 MiB budget
is for retained packets alone. Checksumming and staging still cost
memory. Output equality with high is not a new perplexity test.

### Replay and next decisive comparison

The [SHA-256 ledger](evidence/mistral-kv-crossover.sha256) names the
executed workers, source guards, controls and audits. Root on the host:
`paired.Ux1VDl/twin.ls01Rt/first-use.OqpVyS/kv-crossover.pIeFZr/`;
`resident/` and `ephemeral/` hold the two clocks. From the existing
private first-use environment use fresh, empty execution directories:

- Crossover: `scripts/score_kv_crossover.py`, then
  `scripts/audit_kv_crossover.py --help` for the sealed mixed, low, high
  and native reference arguments. Batch is eight, not the serving batch.
- Resident: the recorded `resident_worker.py PERIOD ROW` runs the pinned
  native `quality-history64` executable; see
  `scripts/audit_resident_short_clock.py STUDY INPUTS` for independent replay.
- Transient: use `scripts/clock_twin_live.py` with `--panel ephemeral`
  in both arm orders; its audit requires `--constant-reference` pointing
  at the original constant panel. The original WSL source guards are
  separate hash-bound receipts; the repository replay records opened
  packs inside each worker receipt.

Next, test the *whole-model* constraint. Today 227 common tensors alone
occupy 13,934,542,848 B. Stream the 160 common attention/down matrices
layer-by-layer from the existing packed bank; keep KV on GPU. Check
numerical equivalence before timing, then try a **2.5 GiB Torch allocator
cap**, record total device use separately, and compare to native Q4
offload under matched whole-host and whole-device limits. A Torch cap
alone does not constrain llama.cpp or prove an equal-resource result.
Do not extend the dense conclusion to Marian or MoE until this works.
