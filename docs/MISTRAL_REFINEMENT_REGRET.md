# Can knowing the correction before buying it improve Mistral language?

Calibration-only diagnostic registered before scoring. GPU 0 on Windows/WSL2;
existing authenticated Mistral-7B-v0.1 V4 bank; no downloads, test split, or
reserve. Panel A only (64 × 64 input IDs, sealed labels outside the workers).
Keep 128-channel groups, W6 attention, W4 gate, W2 parents, exact down
exceptions, and **(20;60,12,0)** purchases at every token and layer.

Four full causal paths: cheap two-pass control, privileged up only, privileged
down only, and both. For up, sort groups by squared norm of the gated actual
W4-minus-W2 output on the current input. For down, for each group's actual
intermediate z compute e[j] = ||(W8_g − W[j]_g) z_g||² for j=W2,W4,W6.
Buy the 60 largest e[W2]−e[W4], then within those 60 buy the 12 largest
e[W4]−e[W6]. Break score ties by original physical group ID; negative
gains are permitted. If a role is cheap, use the frozen gate/activation
energy rule for that role, on the path's own hidden states. No token labels
or gradients used for ranking. Ignoring interactions between group output
vectors and optimizing projection error instead of NLL makes this
**neither optimal nor an upper bound**.

Primary decision: both privileged vs cheap on 3,072 suffix targets.
At least 1% lower pooled PPL, both 32-window halves lower, paired window
one-sided 95% upper NLL <0 → pursue a predictor that does not read the
unbought packets. Otherwise prioritize the W2 representation; this does
not rule out all routers. Report both isolated roles and their NLL
interaction, all four absolute PPLs and matched llama.cpp Q4_K_M. The
control must reproduce its prior compact logits byte-for-byte. Verify
independent rank/depth and group score witnesses. All four **applied**
masks cost 422,051,840 optional bytes/token; privileged inspection is
extra and unpriced. No SSD, throughput or family-promotion claim.

## Result: little headroom for this particular selector

Mistral-7B-v0.1, WSL2 RTX 4090 GPU 0, 4 GiB host scope, no swap;
teacher-forced calibration A. Independent audit checked 192 scalar
group SSEs against separate FP64 matvecs (max relative difference
6.43e−8), each layer's witness masks, the baseline's previous output
bytes and the separate 33-layer Q4 worker's raw vocabulary logits.

| Selection information | PPL | Change vs cheap | One-sided 95% upper |
|---|---:|---:|---:|
| Cheap gate/activation | 12.02804 | — | — |
| Privileged up only | 12.00007 | −0.233% | +0.302% |
| Privileged down only | 12.03753 | +0.079% | +0.222% |
| Both privileged | 11.99550 | −0.271% | +0.255% |
| External Q4_K_M | 11.68322 | — | — |

Both vs cheap: 34/64 wins; halves −0.317%, −0.224%; NLL interaction
−0.001170. Both vs Q4: +2.673% (upper +4.144%). On its own intermediate,
the both-privileged witness bought 1,884/1,920 of the same W4 down groups
and 372/384 of the same W6 down groups as cheap activation ranking.
No predictor promotion; not evidence that all routers have this limit.
We moved to the [two-state W2 screen](MISTRAL_W2_TRELLIS.md).
