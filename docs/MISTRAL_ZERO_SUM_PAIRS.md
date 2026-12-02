# Can matched Mistral stripes donate their high plane within a layer?

Protocol before new fits. Same four GGUF sources, original BF16 activations,
32 layers × 112 pairs of 128 rows, and disjoint halves/panel A as in the
[one-high study](MISTRAL_COMPLEMENTARY_STRIPES.md). No further downloads.
Each pair can choose mask 0/1/2/3 (bits: gate high, up high). Low = Q2_K;
high = original Q4_K stored as coarse parent plus optional low two bits.
Prices are 0/1/1/2 high allocations. Use exactly 112 high roles out of
224 in **each** layer. Minimize the sum of measured SwiGLU product SSE on
the first 16 fit windows by dynamic programming; break ties in mask order
0,1,2,3 at the last differing group. Freeze before examining the second
16 windows. Report held error vs frozen one-high and a 56-stripe shift
of the new choices (same costs and counts). Reproduce both stock one-high
error tables before using the new tables.

Keep all three binary file lengths and the entire package price, including
the manifest, equal to the one-high bank. Unaudited offsets or omitting
zero-child entries from the index are not savings. Independently read
both prefixes; compare all full endpoints to source bytes. Score one
frozen full model on A regardless of the SSE result, using the resulting
verified endpoints. Repeat the one-high eager control and qualify Q4.
Require both half-panel changes and the one-sided 95% upper <0 against
one-high and the better matched static (Q4-gate/Q2-up); against external
Q4_K_M all three must be ≤+1%. Use 10,000 paired whole-window draws,
seed 620476; A is development. A pass merits independent confirmation,
never a publication or latency claim on its own. No C/E on a miss.

## Result: equal-size routing works; the language improvement is not robust

Windows/WSL2, guest ext4, physical RTX 4090 GPU 0 only, driver 610.88,
PyTorch 2.7.1+cu126, deterministic FP32 graph, TF32 off. Mistral-7B-v0.1;
only gate/up changes relative to the existing eager GGUF control. No new
downloads. This private two-prefix experiment does not replace the released
four-stage HARP-Q format, and does not establish whole-model storage savings.

Each layer used exactly 112 high planes. Counts over 3,584 pairs:
350 both low, 160 gate high, 2,724 up high, 350 both high. The two shared
columns of the four-choice error grids replayed the earlier binary experiment.
On **held** teacher activations the new rule reduced pooled SwiGLU product SSE
from 674,778 to 548,789 (−18.67%); shifted choices cost 1,048,723. The
four files together are still **1,673,914,919 logical bytes** and
1,673,928,704 allocated guest bytes. All 7,168 projection stripe endpoints
were checked against their original packed bytes before language scoring.

| Development A: 64 histories × 48 scored suffix targets | PPL ↓ | New full minus control, relative PPL | One-sided 95% upper |
|---|---:|---:|---:|
| External llama.cpp Q4_K_M | 11.68322 | +1.332% | +2.309% |
| Unchanged Q4, same eager graph | 11.66360 | — | — |
| Static Q4-gate / Q2-up, same graph | 11.92903 | −0.756% | +0.264% |
| Previous one-high placement | 11.84262 | −0.032% | +0.374% |
| **New placement, all optional planes** | **11.83886** | — | — |
| New placement, base only | 13.10086 | — | — |

Pairing is by history, not token. New vs previous was **+0.276%, −0.339%**
on the two halves; new vs external was **+1.723%, +0.942%**. The previous
placement and unchanged eager Q4 both reproduced the earlier complete
prediction archive hashes. The frozen candidate **misses all three**
predeclared comparisons; no independent C/E, deployment, latency, or
new model-family evaluation on these results.

## What the actual layer requests proved

For gate/up, a label-blind GPU worker requested the next layer by number.
A separate CPU reader authenticated that layer's pairs (CRC32C, SHA-256,
parent identity), sent the still-packed bytes, and waited for the next
request. Activations stayed on GPU. Low and high roles were decoded and
assembled there; zero-child groups never issued a child read. In a second
process tree, the optional file was **not even mounted** for the base
reader. Application payload actually read across all 32 requests:

| New placement | Mandatory | Optional | Result |
|---|---:|---:|---|
| All planes | 1,203,765,248 B | 469,762,048 B | 32 layers complete |
| Base only | 1,203,765,248 B | 0 B | 32 layers complete; PPL +10.660% vs full |

448 MiB is **per layer-major panel pass for gate/up**, not per decode token
and not a NAND or PCIe counter. It excludes index/manifest, small control
messages, and the separate pinned GGUF used for the rest of the model (hashed
in full on admission). No KV paging, warm-up, throughput or interactive
token-latency measurement here. The two independent processes had separate
4 GiB host scopes: this is **not** a 4 GiB aggregate serving result. Full/base
GPU allocator reserved peak was 4,024,434,688 B for each.

## Why a repeated-call GPU control was necessary

Checking the first call to a serialized TorchScript unpacker was insufficient.
On this stack the same low, coarse and complete inputs matched the vendor
decoder on call 1, then had peak absolute errors 0.04806, 0.04527, 0.04527
on calls 2 and 3 under optimized execution. Scatter/gather was independently
exact. With optimized execution disabled all nine comparisons were exact.
The first multi-layer results were quarantined, **not** used to select an
allocation. The guarded rerun had to match the old one-high archive SHA
before running either new arm. This diagnoses the execution mode on the
pinned stack, not a universal PyTorch bug.

## Reproduction and next decision

WSL private study: `mistral-refinement-regret-v1/zero-pairs.UMzDv7`.
`bank/` contains this exact index/manifest/parent/child. The prior
`pair-stripe.QIsoyn` supplies the independently verified controls. The
private `{one,full,base,q4}/{s,g}.env` describe the actual file mounts;
for reproduction, use fresh output directories and do not expose the label
file to the scorer. The three TorchScript files and the score archive hashes
are bound in `language.json`; decoder arithmetic is in
`scripts/zero_pairs_cuda_decode.py` and the two worker entries in
`scripts/replay_zero_pairs.py`. Each reader and scorer uses the **same
relative socket name** in its arm-specific working directory. Start the
reader before the scorer; no reader is needed for q4.

The [ledger](evidence/mistral-zero-pairs.sha256) and model-free archive
allow the Mac to independently solve all 32 allocations, account for
every layer request, and recompute the paired decision:

```sh
PYTHONPATH=src python scripts/audit_zero_pairs.py build/zero-pairs-proof-v1
```

**Next:** retain the existing serving path. Do not keep optimizing the
same teacher product SSE on panel A: a large gain on that proxy scarcely
changed language. Instead, on a separate fit set, measure matched
per-layer paid-vs-coarse perturbations using next-token loss; reserve an
untouched subset to check whether their ranking predicts actual gains.
Only if it does, test a past-input-only residual purchase policy at a
fixed application-byte budget. Any eventual speed claim needs an
independent quality panel and matched single-request I/O and latency data.
