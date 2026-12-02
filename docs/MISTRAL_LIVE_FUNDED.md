# W6/23 live, closed-loop correctness gate

Frozen before live measurements. Use the already sealed Mistral-v0.1 banks on
WSL GPU 0. Feed only the first 16 development token IDs (rows 0 and 32); after
prefill, feed back the model's own argmax until four new tokens are emitted.
Process one position at a time, including prefill, so no union larger than 23
joint extents per layer can be staged. No prompt continuations, routing trace,
witness activations, source checkpoint or full-precision FFN in the live view.
Keep all 32 KV pairs on GPU. The status is a functional gate, not a Q4, TTFT or
throughput win. Mandatory files fail closed; missing/invalid optional joints
degrade both up and down to the authenticated base.

Compare both host scopes (4/2 GiB, no swap), then use an independently
decompressed layer-major CUDA oracle on precisely the consumed histories.
Require finite outputs, exact generated IDs, relative L2 error per vocabulary
vector ≤0.005, and mean/max absolute next-consumed-token NLL difference
≤0.03/0.15 nat. Report route differences, even for near-ties. Report prefill,
decode, setup and actual guest reads separately; guest O_DIRECT bytes are not
physical Windows NVMe bytes. Do not retune thresholds after a failed run.

## Result: closed-loop gate passed, no speed or language-quality promotion

On Windows/WSL2 GPU 0 the worker visited all 224 projections of Mistral-7B-v0.1
at every single position. The GPU selected groups from the actual gate and
provisional up activations. A group fetched one contiguous authenticated joint
extent; its up and down refinements were applied by the new packed CUDA operator.
No selected-activation replay, dense FFN expansion, checkpoint shard, or fourth
attention stage was available to the live process. The shared output head and
norms are resident, and the input embedding is read one BF16 row at a time.
The selection IDs cross to the CPU for I/O control, not the hidden vectors.
The final logits are copied out for auditing after each timed forward.

| Development prompt | Four greedy IDs (both caps and oracle) | Maximum relative logit L2 | Max absolute next-token NLL difference |
|---|---|---:|---:|
| Row 0 | 403, 835, 264, 1215 | 5.152e−6 | 1.020e−5 nat |
| Row 32 | 288, 302, 2245, 3429 | 2.256e−6 | 3.814e−6 nat |

Both budgets produced byte-identical live logits and routes per prompt. Zero
route differences versus the independently expanded, no-KV layer-major oracle
at **1,216** distinct layer-positions (2 × 19 × 32); all 38 argmax IDs matched,
including the decisions on the self-fed suffixes. The 16-position prompt
prefixes also reproduced the prior sealed batch-64 run's routes and argmax.
No missing or invalid children occurred in these four healthy runs. The oracle
is a quantized reference, not BF16, and these two familiar prompts are not a
language-quality or generalization study.

| Host cap | Guest reads / warm token, incl. row | Weight + row H2D / warm token | Mean decode ms, rows 0 / 32 | 16-position prefill subtotal s, rows 0 / 32 |
|---|---:|---:|---:|---:|
| 4 GiB | 422,060,032 B | 2,495,462,400 B | 2,116.99 / 2,122.54 | 38.49 / 38.53 |
| 2 GiB | 2,174,558,208 B | 2,495,462,400 B | 3,059.41 / 3,155.94 | 52.34 / 53.25 |

The first generated token comes from prefill step 16, so each mean covers only
three following forwards; no population p95, timing significance or comparison
with a competing runtime. No timing warm-up was discarded; prefill starts with
empty application caches. Prefill subtotal sums synchronized forwards, not client
TTFT or setup time. Per forward: wall time from embedding-row request through
synchronized GPU greedy choice, including routing/validation/transfer, excluding
the following CPU logits audit and file writes. WSL2 6.6.87.2, ext4, single RTX
4090, driver 610.88, CUDA 12.9 build targeting SM89, GCC 12, PyTorch
2.7.1+cu126, Transformers 4.51.3, FP32 activations, batch 1, no swap.

- Each warm token read 736 optional extents × 573,440 B, and one 8,192 B
  embedding. At 2 GiB, 1,752,498,176 more parent bytes came from guest storage.
  Cold parent reads were 3,191,865,344 B on the first position. These are guest
  and application measurements, not claims about host disk cache or NAND.
- The same warm 2,084,683,776 B of parent transfers and 410,770,432 B of
  child bodies reached the device under both host caps. Add the embedding for
  the table's H2D amount; the band slot lookup added a separate 7,168 B/token.
  More RAM avoided guest reads, not these copies. Cold maps/exceptions accounted
  for a separate 1,179,648 guest B and 7,389,184 device B.
- Every step checked 32 key and 32 value tensors on CUDA, each of shape
  (1, 8, position count, 128). Peak PyTorch reservation: 1,650,458,624 B under
  its 1,728 MiB cap in all workers (not whole-board VRAM). Host cgroup peaks:
  3,412,905,984–3,692,183,552 B at 4 GiB and 1,695,260,672–1,695,944,704 B
  at 2 GiB. Zero OOM/kill. Both CPU and GPU single-position child stages were
  bounded at 12,836,576 B each.

**Decision.** This verifies the «load just the next disc» mechanism on a complete
dense model, not that it beats llama.cpp. [Previous matched language
panels](MISTRAL_ATTENTION_FUNDING.md) still miss the external +1% quality gate.
Next isolate time spent on file reads, verification, transfers and projection;
test any fast path on these exact histories without changing logits, residency
limits, or digest coverage. Further promotion needs a quality intervention and
a matched longer-clock comparison, not additional claims from three forwards.

## Reproduction on the prepared WSL host

Source checkpoint `c29b621`, WSL study `mistral-live-funded-v1` under the existing
preflight root. Build `harpq_funded_live` in the same offline container and with
the same explicit CUDA flags as the kernel phase of `scripts/run_w2_first_wsl.sh`
(substitute the target and the study's build mount, no downloads). Pinned library
SHA-256: `2cc5f30c2160320c46503dfaaf17386008a795b32b36cb0337821a531307dc03`.
In a fresh study, write `prompt-{row}.i64` from only the first 16 IDs in
`mistral-external-history-v1/model-free/dev.npy` (little-endian int64; prompt
digests embedded in the live worker). From the source directory run:

```sh
bash scripts/run_live_funded_wsl.sh "$r" "$d" 0 4 live-b
bash scripts/run_live_funded_wsl.sh "$r" "$d" 0 2 live-c
bash scripts/run_live_funded_wsl.sh "$r" "$d" 32 2 live-d
bash scripts/run_live_funded_wsl.sh "$r" "$d" 32 4 live-e
# Concatenate result.json tokens from live-b then live-d as LE int64, histories.i64.
bash scripts/run_live_funded_oracle_wsl.sh "$r" "$d" oracle 1cb74a11d179e3565f5c198583769a3df6843ed7be93ad56fdfa13c132c6e5ba
PYTHONPATH=src python scripts/audit_live_funded.py "$d"
```

The first attempted launch stopped before inference because the hidden Windows
drive also hid nvidia-smi. The final worker exposes that executable read-only
while explicitly checking that the Windows user directory is still absent.
Only receipts, source and [digest pins](evidence/mistral-live-funded.sha256)
belong in Git. Independent Mac numerical audit reproduced WSL's JSON byte for byte.
