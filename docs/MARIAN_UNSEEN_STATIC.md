# Confirm Marian on new segments against a physically folded static decoder

Prospective experiment, no new downloads. The existing WMT24++ English →
German file has 958 eligible segments, but the former 256-segment panel
already represented **every** eligible document. This can be segment and
token-sequence disjoint, not document-, model-, domain- or hardware-disjoint.
Use only the same sealed publisher file and original tokenizer. Regenerate
the original panel byte-equivalent in content first. Exclude its segment
IDs, exact source token sequences and exact target token sequences; exclude
the corresponding sequences from all 4 authored calibration and 12 test
pairs too. Reject within-new-panel duplicate source or target IDs/sequences.
Order documents/segments by SHA-256 using new fixed prefixes
`harpq-wmt-rep-doc-v1:` / `harpq-wmt-rep-seg-v1:`; take one per
document per round, then 256 segments total, at least 32 documents.
Freeze the panel, blind source-only view and separate teacher view before
any GPU call. No samples or model assets in Git.

At the **320 MiB** native PyTorch limit and 4 GiB host/no swap, compare
the frozen wide dynamic decoder with the strong physical static control
that folds its six calibrated W6 bands into the W4 matrices at admission.
Same trained checkpoint, arithmetic settings, direct encoder frames,
three demand-populated host slots and active GPU KV; no opportunity to
retune either policy. First four independent physical processes:
folded-free, dynamic-free, dynamic-teacher, folded-teacher. Each keeps
encoder block 1 on GPU. Free workers must see no target data; teacher
workers consume only previous target IDs. Hash the full per-step score
vectors and encoder outputs in the free qualification, keep actual IDs,
stop/cap flags, selected ranges and transfer bills. Require identical
encoder outputs across the arms, and independently verify the six folded
matrices and the dynamic cache bills.

Primary quality gate unchanged from the first panel: on these new
segments, dynamic minus folded must have paired one-sided 95% upper
NLL difference <0 **and** lower chrF2 difference >0. Use all targets,
all capped translations, case-sensitive corpus chrF2, 5,000 paired
document resamples, seed 620411. Do not pool panels to rescue a miss.
No full-FP32 quality comparison in this study.

After numerical/traffic admission (not conditional on quality winning),
eight fresh warm clocks at the same cap: folded-H, folded-G, dynamic-G,
dynamic-H forward; then the reverse policy order on reversed sources.
H/G means the same three RAM slots without/with encoder block 1 on GPU.
Two canonical warm-ups each, then 256 measured sources. Per policy compare
G/H time to first token against the earlier ≥10% in **each** round, upper
paired document-bootstrap ratio <1, pooled p95 no worse, jointly for both
decoders. Report mean/median/p95 and average completed translation time.
For dynamic-G vs folded-G, compare actual completed translations per
source, not a fabricated common token history; distinguish the quality
and speed decisions. Same-hardware internal baseline only.
