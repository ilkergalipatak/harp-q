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

## Input seal and reproduction

The freeze reproduced the full old 256 rows and all selection counters before
choosing new rows. Exactly 256 new source and target token sequences survived
on **59 documents**, all represented in the first study, with **12,851** target
positions including EOS. The hash of the entire source JSONL is
`5f9e403833ccb3cbab90c9247cd9617ab6744060dc72cfcc7b470ea82d19bd05`;
panel `f9559f267b8db557977a57c1f2128a5ec3814dc04337548b669ab274981bb569`;
source-only view `1d46049d01efe366e475b8a85351113c79f11945c850ac4046c8558f337995f7`;
teacher view `dee4693a0020f6f2bf273bae3f99c6010689e30cbd0f2e97378af0d71caa3daa`.

On the Windows WSL2 host, the new study lives under
`classic-marian.wPmFHU/wmt-study/unseen-static-v1` (relative to the
existing private preflight root). No new download, training or calibration.
Use `scripts/freeze_marian_replication.py` with the existing original WMT
and authored panels. Set `HARPQ_ME1_EXISTING_CORE` to the qualified thin
fixture. Supply the *directory* containing the two views as argument 8 to
`scripts/run_marian_full_stream.sh` and `--unseen-quality` or
`--unseen-clock` as argument 9; use a **fresh** output directory each time.
Only the required view is bound inside that worker; the full panel and
the other view are not. The worker compares its view against the compiled
digest and checks that its hidden sibling paths are inaccessible.

After the four quality periods, `scripts/audit_marian_replication.py`
with `--numeric ASSETS SPM` constructs per-segment chrF2 integer counts
on WSL. With `--witness-sha SHA` it instead replays the qualification,
including all six independent matrix identities, actual residual extents,
encoder cache residency and document-level uncertainty. Add `--clocks`
to check every timed translation against its **own** decoder's qualified
output and report the paired endpoints. Corpus text and weights are not
needed for this numeric replay. The 320 MiB limit is enforced on PyTorch's
native allocator, **not** advertised as total driver VRAM.

## Result: target likelihood replicated; chrF2 superiority did not

WSL2, one physical RTX 4090 (GPU 0), driver 610.88, PyTorch 2.7.1+cu126,
batch 1, no TF32, same mature kernel and model assets as the first panel.
All four fresh, no-swap 4 GiB host workers passed the native 320 MiB
allocator probe. All encoder outputs matched across all four workers.
All six static matrices matched their independently assembled hashes;
all dynamic decoder file extents and H2D copies matched the independent
stack-distance replay. Mac reproduced the WSL qualification report byte for
byte (SHA-256 `12e79a046a48a1a1ce0eb628c5e34cda1d26777409bb981e9d0ebd286184f0d9`).

| Frozen decoder | Teacher NLL (nat/target) | Free corpus chrF2 | Generated IDs | Capped translations |
|---|---:|---:|---:|---:|
| Static (folded) | 1.844372 | 51.3977 | 12,619 | 6/256 |
| Dynamic (wide) | 1.842897 | 51.5288 | 12,604 | 6/256 |

Dynamic − static NLL **−0.001475**, one-sided paired 95% upper
**−0.000436**: the teacher result replicated. Free chrF2 **+0.1310**
points, one-sided paired 95% lower **−0.1520**: a positive estimate
but not demonstrated superiority. Exactly 147/256 free ID sequences
were identical. **Joint quality gate failed.** This is neither evidence
that dynamic is worse nor a successful replication of the original
+0.341 chrF2 advantage. Do not pool panels, retune on these rows, or
present the result as a new-document or external-engine win.

As a **post-hoc sensitivity check** on the sealed numeric witness, leaving
out each document in turn gave NLL differences from −0.001774 to −0.001141;
all 59 one-sided NLL upper limits stayed negative. All 59 chrF2 point
estimates remained positive (+0.0081 to +0.1888), but **none** of their
one-sided lower bounds crossed above zero. The joint decision is not
reversed by deleting any one document. These are overlapping subsets,
not 59 new independent experiments.

The four qualifications each read 6,507,577,344 direct encoder file
bytes and uploaded 16,152,815,616 encoder payload bytes. During free
decode dynamic also read **1,272,463,360** optional decoder bytes and
uploaded **1,543,077,888** packed-code bytes. Folded used no optional
reads or code copies *during decode*: it verified six 40 KiB residual
extents and uploaded six 4 MiB matrices at admission. This is not a
zero-I/O claim for the whole static model.

## Result: block residency improved TTFT with either decoder

All eight periods completed. Every one of the 2,048 measured translations
and 16 warm-ups matched its own decoder's qualified token history, EOS/cap
and physical reads/copies. Warm batch-one TTFT includes the encoder;
process/model setup (1.87–2.05 s) and the two canonical warm-ups per
period are excluded. H/G differ only in keeping immutable encoder block 1
on the GPU between requests; both have three host slots. Same WSL2 ext4
files, driver and allocator limit in all periods. This is not cold TTFT
or physical NAND throughput.

| Decoder, placement | TTFT mean / median / p95 (ms) | Mean continuation (ms/token) | Completed translation mean / p95 (ms) |
|---|---:|---:|---:|
| Folded, H | 53.68 / 53.43 / 56.15 | 3.535 | 224.39 / 500.04 |
| Folded, G | 45.02 / 44.85 / 46.81 | 3.527 | 215.36 / 497.22 |
| Dynamic, H | 57.62 / 57.20 / 60.83 | 5.947 | 344.45 / 800.29 |
| Dynamic, G | 49.45 / 48.91 / 52.33 | 5.989 | 338.35 / 827.13 |

The joint TTFT gate passed: **−16.13%** for folded (two G/H round
ratios 0.8387 / 0.8387, paired document 95% interval [0.8364, 0.8410])
and **−14.17%** for dynamic (0.8655 / 0.8511, interval [0.8552, 0.8616]).
Pooled p95 TTFT fell in both. Per 256 measured sources in each round,
both decoders went from 768 to 512 direct encoder reads and from 1,536
to 1,280 uploads: **3,228,565,504 fewer file bytes** and **3,228,041,216
fewer H2D bytes**. Optional decoder traffic did not change within a policy.
These first-token savings do not imply faster continuations. Dynamic
full-sentence p95 actually increased with G (800.29 → 827.13 ms).

At G, dynamic took **57.11% longer per completed source** than folded
(338.35 vs 215.36 ms, ratio interval [1.5442, 1.5997]; both rounds slower).
The denominator is completed translations, not a made-up common token
stream. For this deployment, use folded + G when latency is the priority.
The portable systems result is **placement within this implementation**;
dynamic yields a small likelihood gain, not a demonstrated quality–speed
Pareto win against the matched static decoder. No new model, GPU or
external-engine comparison. Keep both WMT panels out of future tuning.

WSL and Mac independently produced the same final report bytes:
`525e906b08855d90dbd6828bb520481a0f9bce7affd33480d245cbeb46d3177f`.
The [evidence ledger](evidence/marian-unseen-static.sha256) pins the 12
workers, both reports and replay archives; no weights or benchmark payloads
are in Git.
