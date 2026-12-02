# Equal-byte progressive width vs depth, dense Mistral

Register before scoring. The confirmed W6/23 engine buys four 143,360 B
leaves for each of 23 ranked FFN bands at every layer. Each extent contains,
in order, up's W4 refinement and down's T4/T6/T8 refinements. Does paying
less for the tail of the rank list improve the quality of *the same amount
of on-demand data*? Freeze W6 attention, BF16 exact down coordinates, gate
W4, up/down G0 bases, learned channel order and provisional gate×up group
energy. No fit, new weights, text, checkpoint, external labels or reserve
files in model workers.

| Arm | Up W4 groups | Down T4 | Down T6 | Down T8 | Leaves per layer |
|---|---:|---:|---:|---:|---:|
| Sealed W6/23 control | 23 | 23 | 23 | 23 | 92 |
| Primary: widen to 30 | 30 | 30 | 30 | 2 | 92 |
| Broad/shallow diagnostic | 46 | 46 | 0 | 0 | 92 |

Nested sets are prefixes of the same stable energy rank on **each arm's own
hidden states**. Every group still has both mandatory parents; no later leaf
alone. Arithmetic price 32 × 92 × 143,360 = 422,051,840 optional bytes per
decode position. Broader arms use more extents, so equal framed bytes do not
imply equal I/O latency. The language scorer expands endpoints for independent
quality testing; it is not a serving benchmark. Validate all four physical
prefixes against NumPy on a tile in every layer, and reproduce the original
23-group predictions on both panels before interpreting other arms.

Primary requires paired 95% upper NLL <0 vs W6/23 on both pre-existing
64-window panels; separate external development upper relative PPL ≤+1% vs
matched Q4_K_M. Same 48 suffix targets/window, fixed 10,000 window bootstrap
draws. Report shallow results even on reversal; do not choose it post hoc
as a new primary. Real selected partial reads, an integrated kernel, longer
clocks and separate hardware remain separate gates for a winning policy.

## Result: 30 improves both panels; 46 loses both

Lower perplexity is better. The 23-band control reproduced the sealed compact
predictions on both panels exactly, including last-position full-vocabulary
logits. Runs used the same 4090, CUDA/PyTorch/Transformers versions, sources
and scoring procedure as [W6/23](MISTRAL_ATTENTION_FUNDING.md); batch 64,
64 positions, 3,072 scored suffix targets per panel, fresh 4 GiB no-swap
scopes, W8 attention files not mounted. No timings from the quality scorer.

| Fixed path | Development PPL | Second-panel PPL | Upper 95% relative PPL vs W6/23, dev / second |
|---|---:|---:|---:|
| Matched llama.cpp Q4_K_M | 11.9734 | 13.3127 | — |
| W6/23 | 13.0522 | 14.1348 | — |
| **W6/30, 2 deepest** | **12.9241** | **14.0257** | **−0.48% / −0.24%** |
| W6/46, shallow | 13.6238 | 14.9012 | +6.48% / +7.45% |

Wide30's mean paired relative PPL changes vs W6/23 were −0.98% / −0.77%;
41/64 and 40/64 windows improved. Versus Q4, its one-sided 95% upper gaps
were **+9.73% / +7.17%**, not within +1% on development. Spreading the same
money more broadly helps **only to a point** on these panels. The experiment
does not identify an optimal width or establish gains on unseen corpora.

**Physical check:** row 0, position 16, 32 layers. For each arm a separate
GPU operator recomputed the ranks on the captured layer inputs. Using
O_DIRECT, it read one aligned range per chosen group from the real joint
file, authenticated the purchased leaves including ancestry and verified both
up/down outputs against the dense oracle. Up to 1.29e−6 relative L2 error.
Wide30: 960 extents, 422,051,840 guest B. Shallow46: 1,472 extents, the
same 422,051,840 guest B. Comparable W6/23 needs only 736 extents. These
are optional bytes for all 32 layers, not whole-token time or total resident
model size. The replay used fixed layer inputs, not a live 30-band decode.

**Next decision:** integrate width30 with variable-depth up/down kernels;
the ranks must come from live activations, not this replay. Avoid padding
every slot to T8: the sealed body lengths are 139,296 / 140,288 / 139,264 /
139,264 B per group-stage. A compact 30/30/30/2 slab needs 12,843,968 B
(only 7,392 B above W6/23); precharge both host/device and price the extra
requests. Check against an independent oracle on self-fed inputs and clock
at both caps. Do not project the [23-band overlap clock](MISTRAL_FUNDED_COST.md)
onto 30 bands. Separately, closing the external gap likely requires improving
the low-bit base representation: changing coverage alone has not passed it.

Reproduce on the prepared WSL study `mistral-funded-cost-v1`, source
`455383c`: `run_seven_gains_wsl.sh ladder ROOT STUDY`, then `ladder-gate`,
then `ladder-op ROOT STUDY <ladder/result.json SHA256>`. Offline:
`PYTHONPATH=src python scripts/audit_leaf_ladder.py STUDY SEVEN EXTERNAL W4
LEARNED FLOOR`. The [digest ledger](evidence/mistral-funded-cost.sha256)
pins the raw receipt roots; model weights and raw benchmark dumps are not
in Git. On independent Mac replay all fields matched except one ULP in the
external second-panel reference PPL (1.78e−15); no choice, threshold,
reported interval or candidate score changed.
