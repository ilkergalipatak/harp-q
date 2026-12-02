# Can the fixed policy be replicated by a static mixed Mistral?

Original frozen comparator design. Results follow below. The 210 MiB HARP candidate
retains terminals on even layers for the entire request. It does not
change quality with the token. On this schedule a static model can choose
*the identical gate and up matrices*. This control matters even if HARP
beats uniform Q4 in storage traffic or latency.

- On each of 16 even layers choose the existing native Q4_K group; on
  each of 16 odd layers choose the existing learned parent/middle pair.
  Do not learn a new selector, quantize again, or use held-out text.
- There are 224 groups of each kind. Compact packed payload:
  `224 × (4,718,592 + 3,735,552) = 1,893,728,256 B` (1,806 MiB).
  Keep the first 34 even and first 16 odd groups by layer/group index;
  `34 × 4,718,592 + 16 × 3,735,552 = 220,200,960 B` (210 MiB).
  This exact whole-group quota uses no timing or token history.
- With one contiguous read per uncached group, this construction predicts
  398 calls and 1,596 MiB per full pass, versus 448 calls and the same
  bytes for paired HARP. The compact bank, cache fill and serving graph
  must actually be built and timed to turn that prediction into evidence.
- Offline witness: `scripts/witness_static_lane_twin.py` compares 64
  projected matrix digests from the already sealed, independent native
  decoder and learned-middle oracle against the real resident graph.
  This tests identities and accounting, **not execution of the static twin**.

Verified on WSL from the sealed real banks: all 64 gate/up digests
matched. The 34/16 whole-group quota retains exactly 220,200,960 B,
leaving 1,673,527,296 B across 398 groups. The measured four-arm clock
did **not** include this fifth method. Original witness SHA-256
`03bdf921c449dff1af952bc6ad9578348afc6667df5fc31a76a17c8e2a4ee728`.

Next GPU protocol: construct the flat static bank losslessly; independently
authenticate the original stripe-level payloads (including both logical
packets on odd layers), not just an outer group hash. No reads from the
discarded representations during runtime. Charge cache fill and all actual
direct reads; require exact GPU matrix hashes, all 227 common tensors and
full-vocabulary logit identities vs paired HARP at every compared step.
Use the same GPU-0-only single-pass kernel, capacities, no-swap scopes
and A histories as the [four-arm clock](MISTRAL_PAIRED_EXTENT_CLOCK.md).
Repeat in both orders in fresh processes; apply the same median, p95,
ready-TTFT and prompt-win criteria without weakening them.

Then test a varying budget or demand *only if defined prospectively*. At
fixed quality, cache and histories, a static twin winning is evidence
against attributing a latency benefit to the progressive format. It does
not test the separate ability to change precision without another model.

## Fixed 210 MiB clock: no HARP advantage over the exact-weight twin

Completed on physical RTX 4090 GPU 0, driver 610.88, Windows/WSL2 ext4,
PyTorch 2.7.1+cu126, Triton 3.3.1, deterministic FP32, TF32 disabled.
Batch one, 16 input tokens then eight teacher-forced decode steps.
AB/BA isolated processes, one unmeasured request per scope, four matched
A histories / 32 measured decode observations per arm. Same 4 GiB/no-swap
host scope and 16 GiB PyTorch allocator cap. Pack and cache bytes below are
gate/up only. Both arms also keep 13,934,542,848 B of common tensors on GPU;
this is not a near-zero-total-VRAM result.

| Fixed policy, same weights | Paired HARP | Static mixed twin |
|---|---:|---:|
| Ready first token median, ms | 1,554.76 | 1,506.71 |
| Median decode, ms/token | 1,446.15 | 1,426.33 |
| Decode p95, ms | 1,491.31 | 1,475.83 |
| Actual guest read per forward, MiB / calls | 1,596 / 448 | 1,596 / 398 |
| Cold cache admission, MiB / calls | 1,008 / 672 | 210 / 50 |
| Admission time in two fresh scopes, ms | 944 / 929 | 196 / 187 |
| Process model-open to first argmax, s | 20.24 / 20.36 | 18.71 / 18.79 |
| Peak reserved GPU / guest host bytes | 14,740,881,408 / 1,078,390,784 | 14,745,075,712 / 1,082,322,944 |

HARP medians on prompts 0–3: 1,460.616 / 1,453.468 / 1,432.011 /
1,427.152 ms. Twin: 1,431.973 / 1,428.392 / 1,431.996 / 1,424.074.
**HARP − twin:** +1.39% median, +1.05% p95, +3.19% ready first
token; 0/4 prompt wins. The twin was nominally faster on 4/4, but its
1.37% median reduction also **missed** the >5% effect size. Neither
passes; this is not a statistical test of equivalence. The prior win over
uniform Q4 cannot be interpreted as a speed advantage over *all* static
formats. Its paired I/O gain vs the separate HARP layout remains valid.

The 1,806 MiB twin was materialized and every selected source stripe was
authenticated, including both odd-layer components. Both implementations
match the same independent matrix oracle (128 checks); all 54 full-vocab
score vectors matched bitwise and the largest archived-score error was
0.0000210. A separate 2,253,774,848-byte common-weight pack excludes every
gate/up tensor; the original GGUF is not opened even at startup. The WSL
Python file-open guards witnessed only the appropriate projection pack
alongside the common pack; these are application-level checks, not device
telemetry. All 227 common tensors passed the original dual-decoder and
content checks. The change of common-weight startup source means cold
times should only be compared **within** this study.

## Next gate: can the twin also change precision?

Do not force the static comparator to load a second model on a budget
change. Before timing transitions, test a cheaper alternative: on even
layers extract the native Q4 digit from the *same* compact twin group;
preserve it on the learned protected channels and use `(digit & 14)+0.5`
on the remaining channels, with the original Q4 scale/minimum. Odd layers
already store the learned middle. Require all 64 device matrix hashes to
equal the independent all-middle oracle. This identity gate is **not**
a zero-cache clock. If it passes, compare both paths across one live
0 → 210 → 0 MiB budget trace. Batch one, prefill 16 at low precision,
decode steps 1–2 low, 3–6 high, 7–8 low. Keep the same growing KV history;
charge actual cache admission, evictions and each transfer at its step.
Do not substitute scores from an independently restarted high/low graph
for a mixed-history reference, or infer quality from matched argmax alone.

For the live trace, both processes must start with zero packed projection
cache (not a logical quota on a prefilled allocation). Admit at step 3
and release at step 7 inside the stopwatch; synchronize and allow the
allocator to return unoccupied blocks. The previous GPU KV tensors must
survive both transitions. Fresh AB/BA processes, row 4 warmup and the
same four matched A requests. Primary: median full nine-forward request
time from the sum of charged intervals, excluding score auditing; require
>5% lower, >=3/4 matched request wins and non-worse pooled decode p95.
Report both directions and signed differences. Distinguish physical
guest reads, packed cache and allocator peaks. Separately check the
mixed-history logits against each other at all steps; archived static
sequence scores are not an oracle once histories diverge.

## Live result: quicker requests, worse tail at admission

The compact twin reconstructed the exact low endpoint: all 32 converted
even-layer gate/up GPU matrices and all 32 already-middle odd-layer
matrices matched the independently sealed middle oracle. This first WSL
identity run reused its packed cache to isolate decoding. The subsequent
timed runs really started at zero: no projection prefill, no projection
read and no packed device cache before the first low forward.

| Live 0 → 210 → 0 MiB, transition time charged | Paired HARP | Exact-weight twin |
|---|---:|---:|
| Median charged time for all nine forwards, s | **15.813** | **21.184** |
| Median decode step, ms | 1,523.07 | 2,388.54 |
| Decode p95, ms | **3,118.25** | **2,531.55** |
| Median fill / release at the switch, ms | 970.01 / 1.55 | 244.06 / 1.89 |
| Actual guest reads per request, MiB | 15,372 | 15,624 |
| Direct reads per request | 4,704 | 3,882 |
| PyTorch reserved MiB after steps 2 → 3 → 7 | 13,798 → 14,008 → 13,798 | 13,798 → 14,008 → 13,798 |
| Process peak device / guest host bytes | 14,734,589,952 / 1,080,238,080 | 14,734,589,952 / 1,082,589,184 |

Four matched request times in seconds: HARP 15.951 / 16.108 / 15.675 /
15.620; twin 21.403 / 21.697 / 20.965 / 20.889. HARP was **25.36%
lower** on the median total, 4/4 wins, but its pooled decode p95 was
**23.18% higher**. Neither arm met the registered joint gate. All four
slowest HARP decode steps occurred at admission (3,032–3,141 ms). The
initial bulk fill re-authenticated parents and middles before terminals:
1,008 MiB against the twin's 210 MiB. This identifies a concrete tail
cost, not the sole cause of the whole-request difference. For example,
even high steps 4–6 were slower for the twin here than in the separate
fixed clock. Do not attribute the entire 25% to a 252 MiB traffic
difference. This is one balanced pilot on four reused prompts.

Both arms kept the same active KV objects across the switch. Across
all 54 matched forwards, **every full-vocabulary score vector and every
full live KV content digest** agreed. The three initial low forwards
per request also matched the archived pure-middle reference within the
score tolerance. Input histories were teacher-forced, not generated
independently. No KV was paged to SSD; hashing used transient CPU copies
outside timing. No BF16 quality or long-service tail claim.

### Next controlled test

Replace bulk admission with admission *on first use* for **both** arms.
When HARP first needs an even layer at high precision, its parent and
middle have just been read and authenticated for that very forward; fetch
and authenticate the terminal once at that group, use it immediately and
retain only its packed bytes. No ancestor check is elided. The static
twin should fill its chosen groups on the first high forward too, not
pay a gratuitous second read. Keep a constant-high run with the same
live workers as a timing sanity control; then repeat with genuinely
fresh timing prompts before claiming robust adaptive serving.

### Reproduction and scope

Use the [paired clock environment](MISTRAL_PAIRED_EXTENT_CLOCK.md) and
`TWIN` (fresh absolute directory), `PAIR` (original paired directory),
`EQ` (original Q4 bank directory). Link `PAIR/coupled.pack` and
`PAIR/layout.json` into TWIN without copying model weights. In the
original 4 GiB/no-swap scopes run `scripts/clock_static_twin.py pack`,
then `identity`, then `run paired 0`, `run twin 0`, `run twin 1`,
`run paired 1` and `audit`. For live replay first run
`scripts/clock_twin_live.py low-identity`, then use a fresh cwd for
the same four `run` calls and `audit`. The replay low-identity command
uses **no** packed cache (unlike the original untimed identity probe);
the same 64 output hashes are required. Evidence comes from the private
WSL workers, not from Mac timings. Original directory
`paired.Ux1VDl/twin.ls01Rt/{.,live}`.
[Receipt identities](evidence/mistral-exact-twin.sha256).
