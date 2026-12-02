# Two-state W2 parent: fixed-rate real-weight screen

Registered after the privileged-router screen and before fitting or scoring
this codec. Only WSL GPU 0 and the two existing SHA-256-bound BF16 shards.
No language data in conversion. Same 128×128 tiles, same FP16 scale per
64 weights and one byte per four weights. Start state zero for each scale
group. State zero uses the existing 256×4 Gaussian dictionary; state one
uses the same dictionary multiplied by the fixed normalized 4×4 Sylvester
Hadamard, rounded to FP16. The low bit of each byte is the next state.
At fixed scale choose the minimum squared-error path by two-state Viterbi;
alternate with the existing two rounded-scale least-squares steps. Only
change W2. Re-encode all subsequent residuals relative to that parent
with the original independent V4 code. Do not reuse a previous child's
ancestry, modify released files, or claim trellis coding as a new invention.

Compare original V4 with this one candidate on the pre-existing eight
tile coordinates per matrix, all 32 layers, both FFN roles (512 tiles).
Exclude the same exact down exceptions in both SSEs. Check rate at every
available prefix and independent CPU decode of the GPU bytes. Screen
passes only if W2 pooled SSE falls ≥2% in **both** roles, W2 improves in
at least 24/32 layers per role, and no pooled available upper-prefix SSE
rises >2%. This is a codec screen, not a language or I/O result.
If it passes, bind the codec separately and build a new bank for a matched
full-model language calibration; if it fails, do not build or deploy it.

### Full-model gate registered after the weight screen, before bank conversion

Weight gate passed (512 tiles, 32/32 favorable W2 layers in both roles).
Build separate immutable `HQTCBANK1` with an `HQTCBK01` descriptor;
same physical prices and W6 attention/W4 gate/exact down exceptions.
Use the cheap (20;60,12,0) split route *unchanged*, not privileged
information. Calibration A compares against the bit-reproduced stock
coarse split and matched external Q4 from the router diagnostic.
Require ≥1% lower PPL, both halves lower and one-sided paired 95% upper
NLL <0 vs the coarse split for a fresh-panel replication. Record external
upper relative PPL (target ≤+1%) separately; no publication/family opening
on calibration alone.

Freeze train-only panel E (seed 620517, disjoint from A/B/C/D and
their historical exclusions) before A scores. Do not score E unless
A passes the internal gate. Replicate the unchanged cheap router at
identical price against V4 and matched Q4_K_M, same thresholds as above.

### Localization registered after A failed (E remains sealed)

Use a new isolated worker on **A only**. Cross the two codec choices in
up and down (V4/V4, trellis/V4, V4/trellis, trellis/trellis). Decode both
original catalogs independently; select entire projection endpoints, never
mix a residual with the other codec's parent. Freeze the purchase rule
and price. Reproduce both earlier endpoint controls byte-for-byte. Report
both single-role effects, halves, uncertainty and the NLL interaction.
For a role to motivate a new, separately designed candidate require ≥1%
lower PPL, both halves lower and paired upper NLL <0. No model promotion
or reopening E on the basis of this post-failure diagnostic.

## Verified results

On 8,388,608 real weights, both W2 roles improved in every sampled
layer (32/32 each). Ratios of new SSE to independent-V4 SSE (lower is
better); maximum relative discrepancy with the archived tile baseline
2.34e−9. The two-state and original W2 bodies are both 4,608 bytes/tile;
each later body is 4,352 bytes. All sampled prefix decodes matched on CPU
and GPU. These are weight metrics, not token likelihood.

| Projection | W2 | W4 | W6 | W8 |
|---|---:|---:|---:|---:|
| up | 0.93875 | 0.91734 | — | — |
| down | 0.93863 | 0.91735 | 0.88093 | 0.84539 |

Full bank: 543,162,368 up-base + 532,676,608 down-base + 2,055,208,960
optional bytes and one 4,096-byte descriptor, same sizes as the original.
Bank catalog SHA-256 `f188d9f860cefdc633e31c4c1670be959f8732ad6055ae11acd721ea562d7858`.
Full-model Mistral-7B-v0.1 on WSL2 / RTX 4090 #0; separated 4 GiB
host scopes, no swap. Panel A only, 64 windows × 48 suffix targets.
All HARP-Q arms apply 422,051,840 optional bytes/token using the cheap
selector (logical cost, not measured SSD I/O). No latency/generation claim.

| up codec / down codec | PPL | Relative to V4/V4 | One-sided 95% upper |
|---|---:|---:|---:|
| V4 / V4 | 12.02804 | — | — |
| Two-state / V4 | 11.92041 | −0.895% | +0.068% |
| V4 / two-state | 12.22515 | +1.639% | +2.379% |
| Two-state / two-state | 12.09641 | +0.568% | +1.860% |
| Matched external Q4_K_M | 11.68322 | — | — |

Primary: both roles vs Q4 +3.537%, upper +4.966%; both vs V4 also failed.
The exploratory crossed worker reproduced both independent corner outputs
byte-for-byte. Only-up won 41/64, both halves improved, but the paired
upper crossed zero and the mean missed −1%. Only-down won 19/64; both
halves worsened. Interaction −0.001598 NLL. Do not promote either.
E was sealed before A scoring, **not scored**. No more selection on E.

Next: on fixed *actual* intermediate activations, compare W2/W4/W6
down output errors against the original BF16-stored projection for both
codecs. Separate error on the active columns from error in the rest and
measure their cross-term, which weight SSE ignores. Use a separate fit
panel if that motivates a new activation-weighted converter. This tests a
specific hypothesis; this result alone does not identify its cause.

Model-free [evidence ledger](evidence/mistral-regret-trellis.sha256), WSL
directory `mistral-refinement-regret-v1`. With `PYTHONPATH=src:scripts`:

```sh
python scripts/audit_refinement_regret.py "$study" "$split/split-screen" "$prior/panel"
python scripts/audit_w2_trellis.py "$study/w2-screen/result.json" "$v4/sample/result.json"
python scripts/audit_trellis_cal.py "$study" "$prior/panel"
python scripts/audit_trellis_roles.py "$study" "$prior/panel"
```

On WSL add `--raw` to the first and `--full` to the third command to
check the large local files. The four portable Mac reports agreed with
WSL within 1.78e−15; the tile summary was identical.
