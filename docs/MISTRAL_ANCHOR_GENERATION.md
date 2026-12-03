# Does the Mistral cold-to-warm effect survive feeding back the model's own tokens?

Run only if the [fixed-input graph](MISTRAL_ANCHOR_GRAPH.md) passes its
matched-control and directional gates. Same four existing 16-token
prompts, GPU 0, identical files/precision schedule/limits. No fitting,
downloads, held publication text, or clock comparisons. Evaluate nine
greedy predictions (eight feedbacks), fixed horizon including EOS if
encountered; no sampling or teacher-supplied suffix. Four fresh graphs
per prompt: stock, framed full, permanent partial and cold-to-warm.
Keep the untouched corpus IDs read-only and put each generated ID into a
private request buffer. Bind each consumed ID to the previous actual
32k-way argmax; require the prompt step of stock to reproduce the
prior score/KV archive exactly. The full split control must match stock
for the entire generated sequence, score/KV tolerance .002; otherwise
do not attribute effects to missing children.

Primary: exact nine-ID continuations and first differing prediction vs
stock for warm and partial. Report matched prefix length, not accidental
late token matches after paths diverge. Compare per-logit and KV errors
only while *input* contexts are identical, including the decision that
first diverges. For such calls check identical target input, layer 0–16
KV identity, and local output recovery on every warm decode step
vs stock (rtol=atol=.0002). All arms must satisfy their original read,
RAM, H2D and ownership contracts regardless of divergent text.
This is a deterministic deployment-fidelity check, not perplexity or
scientific evidence of generation quality on four short samples.

## Result

All 16 fresh workers finished on physical GPU 0, with zero host
memory.high events and a board peak of 2538 MiB. Stock and framed full
agreed on all four nine-token continuations and passed the numeric
control. Cold → warm also matched all four continuations, although it
did **not** match stock's full logits or KV at the registered tolerance
on any of the four. Permanent partial matched three continuations; on
the fourth it first diverged at prediction **2** (one-based). No
score comparison after the divergent token was fed back was counted.

| Prompt (existing development row) | Consecutive IDs matching stock: partial / warm | Comparable decisions: partial / warm |
|---|---:|---:|
| 0 | 9 / 9 | 9 / 9 |
| 1 | 9 / 9 | 9 / 9 |
| 2 | 9 / 9 | 9 / 9 |
| 3 | 1 / 9 | 2 / 9 |

Warm decode's local output was bitwise stock on all 32 matched-input
decode calls. The warm target still read 313,507,840 B per history
and transferred 330,301,440 B H2D. This is one matrix, a greedy decoder
and four short reused prompts—not evidence of a general win on text
quality, memory, latency or competing engines. No timing panel opened.
WSL leaf `anchor-greedy.ObLtBq`; audit replayed identically twice:
`"$py" audit_anchor_generation.py | cmp - generation.json`. [Evidence
digests](evidence/mistral-anchor-graph.sha256).
