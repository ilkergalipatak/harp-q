# Four-weight vector prefixes on the same physical FFN bands

This is **not** a claim to have invented residual vector quantization.
[QuIP#](https://proceedings.mlr.press/v235/tseng24a.html) uses lattice
codebooks and randomized Hadamard incoherence; [AQLM](https://proceedings.mlr.press/v235/egiazarian24a.html)
studies additive codebooks with input-adaptive and joint optimization.
Our narrower test is a 4D Gaussian dictionary inside the existing buy-only-
the-needed-band W6/30 policy. Neither paper's model or implementation is used.

Register before fitting or reading language scores. One 256×4 centrosymmetric
FP16 dictionary learned on fixed synthetic Gaussian vectors, no model or
corpus fitting. One byte indexes four input-adjacent weights = 2 index bits
per weight per stage. Take two FP16 group scales per 128 weights at the base
and one at each subsequent stage. Round scales before encoding, fit by two
nearest-code/least-squares iterations then assign final indices; encode the
remaining signed residual recursively. No Hadamard rotation or fine-tuning.
Count a 4,096-byte dictionary once, and payloads, headers and disk alignment
separately. This format is experimental and cannot be decoded as B1-T.

Keep the same 128-channel permutation, 256 exact down coordinates, W4 gate,
W6 attention, width/depth allocation 30/30/30/2, 32 layers and FP32 causal
graph. Offline conversion alone may read the two existing pinned BF16 shards.
Use eight fixed tiles per projection across *all* layers/roles in the
conversion preflight. Compare all available B1 deployed endpoints against
the new prefix at the same BF16 coordinates; test serialized prefix integrity,
independent NumPy decode, GPU decode and byte accounting. These are diagnostic
weight errors; they do not imply a language result. Proceed to a calibration
language test even if local MSE and language might disagree. Compare on the
same separate 16 calibration rows as the previous experiments; only rank
one candidate. Development opens if both eight-row means improve,
at least 5/8 latter rows improve and pooled PPL falls by at least 0.5%.
No publication samples, new downloads, extra GPUs or live speed claims.

### Result — the physical path works; do not promote the quantizer

On WSL2 GPU 0, 512 fixed 128×128 tiles (8,388,608 weights across all 64
up/down matrices) were decoded identically by the NumPy and GPU readers.
Separately, 190/192 independently encoded sample prefixes were byte-identical;
the other two met the preflight distortion tolerance, **not** bit identity.
Sampled weight SSE ratios vs the scalar incumbent (lower is better):

| FFN projection | W2 | W4 | W6 | W8 |
|---|---:|---:|---:|---:|
| up | 0.8150 | 1.2402 | — | — |
| down | 0.8183 | 1.1856 | 0.7895 | 1.5911 |

The full 32-layer bank used 543,162,368 up-base bytes, 532,676,608
down-base bytes and 2,055,208,960 joint-child bytes; the dictionary file
was 4,096 bytes. These are encoded files, **not** peak memory. With the same
teacher-forced histories and channel budget, PPL over 768 calibration targets
fell from 14.604742 to 14.462414 (−0.97453%). But mean paired NLL in the
first/second half changed by −0.031420/+0.011834, with only 4/8 second-half
window wins. The registered gate failed. Neither development panel nor the
publication reserve was scored; the external Q4 comparison was not rerun.

The isolated operator then replayed one calibration token (row 0, position
16) in **each** layer, using the captured activations and independently
recomputing the ordered groups. The healthy path made 960 direct optional
reads, **422,051,840 bytes** in the guest filesystem. A separate fault
worker hid layer 0's file and substituted layer 18's file for layer 17's:
900 groups were admitted, 30 missing and 30 rejected; **408,862,720 bytes**
were charged, including the wrong-file bytes actually read. Those two
layers stayed on W2. Both workers charged 1,077,022,720 cold bytes
for parents, maps, exceptions and dictionary; max projection relative
L2 vs the appropriate dense reference was 8.994e−7 (rounded up).
This is operator replay, not autonomous decode, latency or NAND traffic.

Reproduce from the existing experiment roots using
`scripts/audit_midpoint_groups.py --compose` and
`scripts/audit_v4_prefix.py --physical` (see `--help` for argument order).
The [SHA-256 ledger](evidence/mistral-midpoint-v4.sha256) pins raw receipts,
sample bytes and scored arrays without putting any model payload in Git.
Next hypothesis: keep a good W2 parent and test whether a better **W4 up**
residual helps language. Freeze the policy before a larger disjoint
calibration split; charge any extra dictionary or metadata.
