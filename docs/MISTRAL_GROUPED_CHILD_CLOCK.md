# Grouping Mistral residual packets without changing the graph

Preregistered layout-only test on the WSL2 RTX 4090 GPU 0. Keep HQRPAIR1
parents, original integrity index, all child bytes, stride mask and GPU
decoder unchanged. In each group of eight children write the selected
children first and the others second, preserving order within both sets.
An aligned O_DIRECT read of the prefix must never read an unpaid child;
the complete bank must be invertible, including its unselected tail.
Reopen and verify every packet and dependency. Bind the new bank and old
metadata in a versioned, costed catalog. The private experimental copy is
additional scratch space; price deployment as a replacement, not a cache.

Compare original HARP, grouped HARP and fixed SQ3A0001 in the same ready
session, GPU allocator cap 16 GiB, RAM 4 GiB/no swap, no persistent
gate/up cache, same warmed batch-one 16-token prompt plus 8 observed
decode inputs, full real Mistral-7B-v0.1, KV on GPU. Use all six order
permutations of the three arms on six A rows, after one warmup each on
row six. Log full-vocabulary FP32 digests after, not inside, the timer.
First require exact expanded gate/up weights in all layers, exact HARP
logits, archived-score tolerances, original packet identities and all
guest-read/slot budgets. After those gates, require >5% lower median
decode, no worse p95 or median TTFT, and lower per-prompt median decode
on at least five of six pairs to retain a HARP-specific optimization.
Report the fixed three-bit control even if HARP remains slower. No
new language claims or family promotion from a layout-only experiment.

## Outcome

All 3,584 child packets passed CRC32C, SHA-256 and parent-identity checks
after physical rewrite; reversing the permutation recovered the original
bank SHA-256. The replacement has the same 939,524,096 B disk payload
(the comparison retains an additional private 896 MiB copy). One reopened
4,096 B catalog, original 372,736 B index and selected 1,673,527,296 B
payload make **1,673,904,128 B** per admitted layout billing convention,
10,791 B below the old cap. No extra per-sibling table. Inference reads
only the selected child prefix in each group of eight; the all-bank
authentication at admission is outside the ready-session token clock.

| Six matched prompts, 48 decode observations/arm | Static three-bit | Original HARP | Grouped HARP |
|---|---:|---:|---:|
| Ready TTFT median, ms | 1,502.5 | 2,284.2 | 2,050.7 |
| Decode median, ms | 1,507.3 | 2,292.4 | 2,025.7 |
| Decode p95, ms | 1,564.1 | 2,416.3 | 2,149.6 |
| Direct reads per step | 448 | 2,352 | 896 |
| Guest payload per step, MiB | 1,568 | 1,596 | 1,596 |

RTX 4090 GPU 0, WSL2/ext4, driver 610.88, PyTorch 2.7.1+cu126; same
batch, context, warm-up and cap contract as the [parent clock](MISTRAL_THREE_BIT_DECODE_CLOCK.md).
All 3,758,096,384 expanded FP32 weights matched bitwise in a separate
all-layer GPU check. All 63 paired HARP output digests (54 measured and
9 warmup forwards, including every prompt position) matched exactly.
Maximum target-logit or log-normalizer difference to each arm's archived
reference: 2.29e-5. Guest bytes matched application payload on every
measured step. Common FP32 weights: 13,934,542,848 B; device reserved
peak 14,724,104,192 B; host peak 4 GiB, no OOM.

**Keep as a layout optimization only.** Grouping reduced median decode
by 11.64%, improved 6/6 prompt medians and 47/48 paired decode steps.
It remained 34.39% slower than static three-bit at the median. The
working codec, quality, and selection were not improved by this test.

Replay on WSL with the same environment as the parent clock. Set `EX`
to a fresh private layout directory. In separate 4 GiB/no-swap scopes
run `python scripts/group_mistral_children.py prepare`, then `exact`,
then `clock` from a fresh output directory and `audit` there. The original experiment
extended the pinned WSL pilot in place; the repository uses explicit
experiment hooks. [Receipt identities](evidence/mistral-grouped-child.sha256).
