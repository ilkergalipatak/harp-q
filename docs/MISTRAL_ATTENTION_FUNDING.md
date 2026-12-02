# Fund on-demand FFN groups by dropping a mandatory attention stage

Registered before GPU quality runs. No refit, model download, reserve
or changes to KV cache. The attention prefix and the requested FFN
group count are the only interventions. Keep the sealed learned channel
order, W4 gate, G2 up/down bases and 256 exact down coordinates. No
seven-group gain tables. Mistral-7B-v0.1, same 64+64 windows as the
[learned-group result](MISTRAL_LEARNED_BANDS.md). No global top-k search.

At 4 GiB, fixed placement with attention W6 has zero nonresident
mandatory weight-file bytes on a warm step. Spend the released budget
on 23 of 112 groups at every layer (still ≤430 MB/token). Primary
candidate: all attention W6 + 23. Controls: W8/8, W6/8, W8/23,
W6/full and W8/full. Secondary paid candidate: W6 query/output but
W8 key/value + 21 groups (33,292,288 mandatory bytes at 4 GiB).
Use both panels and same window bootstrap. Require primary to beat
W8/8 on both (upper paired NLL <0), development external Q4 upper PPL
≤+1%, verified wide bytes ≤430 MB; no speed claim without serving clock.
The full endpoint probes whether the attention trade can ever match Q4.
The W8/23 and full controls are not charged as deployment candidates.
Repeat the primary in a separate worker with **all fourth attention
stages unmounted**, bind its logits and selected routes, then check
actual selected FFN packets and the residual file bill at both host caps.

## Result: replicated internal improvement, external threshold missed

| Attention / FFN groups | Development PPL ↓ | Second panel PPL ↓ |
|---|---:|---:|
| Matched external Q4_K_M | 11.9734 | 13.3127 |
| W8 / 8, incumbent | 13.6105 | 14.7692 |
| W6 / 8, isolated attention cost | 13.6705 | 14.8342 |
| W8 / 23, unfunded control | 13.0140 | 14.0716 |
| **W6 / 23, funded primary** | **13.0522** | **14.1348** |
| W6 q/o, W8 k/v / 21, secondary | 13.0421 | 14.1265 |
| W6 / all 112, unfunded | 12.0676 | 13.3329 |
| W8 / all 112, unfunded | 12.0077 | 13.2801 |

Primary vs incumbent: mean relative PPL **−4.10% / −4.30%**, one-sided
95% paired upper **−2.84% / −3.06%**; 52/64 and 49/64 windows improve.
Relative to Q4 the upper differences are still **+10.92% / +8.20%**.
W6 alone is not the gain. Increasing the number of refinements helps,
and losing the last attention stage costs less than it buys. The
secondary's near tie does not establish that it beats the primary; no
separate physical or serving measurement for it. Even the full W6
FFN endpoint (all refinements with attention held at W6) has a +1.605%
development upper gap. More bands alone are not a demonstrated route
to the +1% goal.

The restricted primary worker mounted no stage-4 attention files and
read exactly stages 1–3 for all 128 attention matrices. Its compact
logits, routes and fixed-layer inputs reproduced the factorial worker
bit-for-bit. The separate physical operator on row 0, position 16
authenticated exactly 736 requested joint extents (23 × 32) and
matched all 96 projected vectors to relative L2 ≤1.35e−6.

| Host cap | Mandatory guest B/warm token | Optional guest B | Total guest B | Calls | Read mean / p95 |
|---|---:|---:|---:|---:|---:|
| 4 GiB | 0 | 422,051,840 | **422,051,840** | 736 | 58.08 / 58.99 ms |
| 2 GiB | 1,752,498,176 | 422,051,840 | **2,174,550,016** | 1,628 | 296.28 / 298.43 ms |

At 4 GiB all mandatory projection packets fit across the modeled GPU/RAM
weight pools; they are **not** free to compute or transfer. The measured
guest-direct working-set sweeps include only nonresident weights, no
assumed optional cache hits. Zero warm mandatory file bytes does not
mean zero cold reads or zero H2D. Eight distinct actual token routes,
forward/reverse, 16 timed sweeps per cap after warm-up; same RTX 4090,
settings, corpus, external panels and limits as [the gain study](MISTRAL_SEVEN_GAINS.md).
Do not compare the storage-only mean to another backend's full decode.

Next integration gate: connect W6/23 to a complete batch-one Mistral
decode. Use live gate/up operands, authenticated on-demand joint
extents, GPU KV and measured host/device pools. Compare next-token
logits against this exact primary, account for embedding, compulsory
weights, metadata and children separately, and budget even temporary
prefill unions. The saved live routes already quantify this risk:
across each 16-token prefill an average layer needs **79.77 / 79.35**
distinct groups on the first/second panel, not 23. The largest union
is 107 / 106. Holding just its three downstream frames between the up
and down calls would require up to **46,018,560 bytes** for one layer
(versus 9,891,840 B on single-token decode). These are counts and
prices derived from the routes, **not** measured TTFT. A live runtime
must cap the staging buffer, process smaller chunks, or split reads;
do not quietly treat it as free residency. Until then this is quality and physical operator/IO
evidence, not a serving win. Keep the publication reserve closed.

WSL phases using `scripts/run_seven_gains_wsl.sh`: swap, swap-gate,
swap-paid; then swap-op and swap-io-1..4 (restricted score SHA).
Authored and measured without new downloads. [Receipt pins](evidence/mistral-attention-funding.sha256).
Append `--swap` to the [portable audit command](MISTRAL_SEVEN_GAINS.md).
