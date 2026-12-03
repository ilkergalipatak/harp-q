# Do purchased middle packets change the 32-layer Mistral language result?

Registered after the local rate-control result, before new language
scores. Three independent WSL2 GPU-0 processes, no download, no held-out
publication text. Freeze the seven-group study's stronger cross-layer
fit tables (the split tariff and the feasible flat dual-version tariff)
from `budget.json`. Do not fit with any language targets. Control: the
previous real first-use schedule (all middle on low calls). All three use
the same hybrid high endpoint at positions 18–21. The 16-token prefill
and positions 16,17,22,23 use their arm's low policy. Use the original
64 calibration histories; score observed tokens only at positions 15–23,
576 paired targets in total. No autoregressive generation claim.

Reuse the existing independent GGUF/C dequantizer for the 227 common
tensors. Source the two progressive projections from the actual stage
banks, authenticated against the 448-group receipts, carrying only the
current layer. Process the first 24 input positions with causal attention
in layer-major order; prior-layer hidden states must flow normally, no
substituting archived activations. This evaluates the same precision
history by position but does **not** time incremental decode or test
KV-cache performance. Control admission requires that all 576 NLLs of
the prior schedule agree with the earlier real cached decode within
0.004 absolute. Every arm must use all layers, exact inputs/masks, a
4 GiB no-swap host scope and at most 8 GiB of allocated GPU tensors.

Use the same external native Q4_K_M scores (verify the original logits
and target IDs); report PPL and paired whole-history effects, 10,000
resamples, seed 620741. External quality screen: one-sided 95% upper
relative PPL and both half-panel differences ≤+1%. Claim an improvement
over the old low schedule only if its upper and both halves are below
zero. Report split versus the equal-budget standalone control as well,
not just vs original. Do not infer better language quality from local SSE,
promote a fixed table as input-dependent selection, or open a timing or
cross-family panel on one development result.

## Full-model result: internal improvement, external gate still open

WSL2/ext4, physical RTX 4090 GPU 0, driver 610.88; FP32, TF32 off,
64 histories × 24 input positions, 9 scored targets/history. This was
an untimed, layer-major quality run, not a live decode-service clock.
Three separate 4 GiB no-swap process scopes each evaluated 32 layers,
224 projection calls and 227 common tensor identities. The old schedule
reproduced the archived incremental KV decode to **5.98e−5 maximum
absolute NLL error** over all 576 tokens (limit 0.004). The auditor also
rebuilt every native Q4 NLL from the two original raw vocabulary-logit
files and labels, within 1e−12. Both candidate allocations were evaluated
using the same actual progressive stage source to isolate the weights;
the dual-version *storage price* is not a second timed engine.

| Low-window allocation | PPL ↓ | vs native Q4_K_M | One-sided 95% upper | vs old schedule (upper) |
|---|---:|---:|---:|---:|
| External native Q4_K_M | 19.28420 | — | — | — |
| Old all-middle first-use schedule | 19.58173 | +1.543% | +2.883%¹ | — |
| Fitted split tariff (221 upgrades) | **19.34754** | +0.328% | **+2.020%** | −1.196% (−0.105%) |
| Fitted stand-alone tariff (217 upgrades) | **19.30601** | +0.113% | **+1.780%** | −1.408% (−0.336%) |

¹ [Earlier true incremental control](MISTRAL_FIRST_USE_ADMISSION.md);
this row's old external interval was not refitted. Split vs Q4 halves:
−0.150% / +0.810%; dual-tariff vs Q4 halves: −0.436% / +0.666%.
Both improve over old in both halves and both pass the internal gate.
Neither meets the external +1% upper margin. Split allocation vs dual
allocation: +0.215% PPL (upper +0.415%); the lower local SSE did not
select the better language model. Neither should be called a new quantizer
or a win over Q4 in practice.

## Same table on both storage layouts

Both allocations above were actually executed with HARP's stage decoder.
Giving HARP the same 217-group table as the dual-version control therefore
gives the **19.30601** result too. Conversely, claiming a language benefit
of HARP over that control by changing its mask would confound the comparison.
The following are two post-language, deterministic **byte** comparisons
for these same weights and cache schedule; no new full compressed pack was
persisted, and the flat serving engine was not timed.

| Same 217 groups | Gate/up bank incl. index | Whole nine-forward weight bill |
|---|---:|---:|
| HARP, shared prefixes | 1,780,891,648 B | 21,023,739,904 B |
| Stand-alone flat high + every required low variant | 2,480,566,272 B | 21,041,238,016 B |
| Flat high + best affordable low variant at HARP's disk cap | 1,779,322,880 B | 22,215,901,184 B |

With space for all low versions, HARP saves **28.21% of this gate/up
bank**, but only **0.0832% of whole-request bytes**. At equal bank disk
capacity it saves **5.366% of whole-request bytes** against this family
of independent compressed whole-group records. The high-only flat bank
uses 1,776,947,200 B, leaving 3,944,448 B. The smallest eligible low
version is 2,375,680 B; no two fit. Enumerating every affordable single
view (charging catalog page growth both on disk and on each query)
selected group 154. Not a universal bound: other static codecs, shared
subrecords, different device representations and storage/VRAM budgets
are outside this enumeration. On the 221-group table the corresponding
equal-disk and unconstrained-disk read savings are 5.267% and 0.0831%.

**Next:** freeze the 217-group table. Materialize and independently read
both compressed layouts at the equal disk cap; compare per-stage requests,
decoded matrix identities and causal outputs on the same actual trace
before any timing claim. On quality, separate the fixed hybrid endpoint's
own gap vs Q4 from error inherited across low→high transitions; do not
tune the 576 scored targets or open Marian/Granite confirmation on this
panel. The asymmetry between SSD footprint and read traffic is a systems
finding, not evidence of new quantizer quality. [Same-table evidence](evidence/mistral-middle-same-table.sha256):
`"$py" price_middle_same_table.py | cmp - same-table.json` and
`"$py" audit_middle_disk_frontier.py | cmp - disk.json`.

### Reproduction

Use the [language ledger](evidence/mistral-middle-language.sha256) and
[upstream operator ledger](evidence/mistral-middle-purchase.sha256), relative
to `gate-transport.wJ5azr` on WSL. In its `middle-live.0ta7Ba` child,
with the existing study environment:

```sh
sha256sum -c --quiet language-source.sha256
sha256sum -c --quiet language-pins.sha256
mapfile -t pins < <(cut -d' ' -f1 language-pins.sha256)
"$py" audit_middle_language.py "${pins[@]}" | cmp - language-summary.json
```

`launch_middle_language.sh` uses exclusive output creation; only rerun
the three GPU workers in a fresh staged directory with the same frozen
inputs, sources and census. No weights, logits or benchmark arrays in Git.
