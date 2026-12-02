# Can the paid W4 up residual recover language quality?

Registered before training or scoring this candidate. Use only the existing
Mistral files on WSL2 RTX 4090 GPU 0. Do not change W2, down at any depth,
attention, gate, the ordering, or the 30/30/30/2 purchase rule.

Fix both index bytes and both scales. Fit a shared FP16 256×256×4
dictionary conditional on (base index, residual index) by minimizing
BF16 reconstruction SSE, with 32 pseudo-observations of average scale²
per cell centered at the original V4 residual vector. Train on physical
up stripes k % 4 == 0 in all 32 layers. On k % 4 == 1 report old/new
error per layer, not just on the pooled sample. The 528,384 charged file
bytes include a versioned header, integrity fields and alignment. This is
an explicitly identified alternate decoder; never silently substitute
the dictionary in the old decoder or publish old frames as a new format.

Freeze 64 new 65-token windows from existing WikiText-2 **train** with
seed 620513, the 512 calibration anchor exclusions, prior sealed training
windows and train requests, before inspecting scores. Score the same
3,072 suffix targets per arm: scalar W6/30 incumbent, V4 unchanged, V4
with only conditional W4 up. Regardless of the local weight SSE, check
real next-token NLL. Require at least 0.5% lower pooled PPL than the scalar
incumbent, both 32-row halves lower, and the paired window bootstrap
one-sided 95% upper NLL <0 vs **both** controls. Do not call this a
publication sample or a serving benchmark. The development panels, external
Q4 comparison, fault testing and 2/4 GiB self-fed clocks remain separate
later gates. Do not advance to other families on a calibration win.

### Registered follow-up after the first fresh panel

The conditional book did not separate from plain V4 on panel A (paired
upper NLL +0.00197). Do **not** carry it forward. Plain V4, the unchanged
control, beat scalar W6/30 on both A halves (pooled −2.68% relative PPL).
Treat that observation as exploratory, not as undoing its earlier failed
small-panel screen. Test this specific unchanged model once on **another**
64 train windows with seed 620514, excluding A as well as all its historical
exclusions. No fitting, conditional book, development or reserve. Primary:
paired 95% upper NLL <0, both halves lower and ≥0.5% pooled relative PPL
improvement over scalar on B. Also measure the frozen, fully GPU-offloaded
llama.cpp Q4_K_M on **the identical histories**; the separate external
quality gate is paired 95% upper relative PPL ≤+1%. An internal win alone
does not pass the external gate, establish a time win, or qualify a family.

### Diagnostic after B, not another confirmation

Keep verified panel B, matched Q4, the plain V4 dictionary, W6 attention,
W4 gate and exact down coordinates. Freeze three counterfactuals before
scoring: 60 and 112 groups with two deep groups as usual, then 112 with
all 112 deep. All selected groups buy W4 up and at least W6 down.
Measure losses vs Q4 and incumbent; infer whether simply buying more of
the existing leaves could close the gap. Prices are exact *logical paid
extents*, not timed SSD observations. Do not call these equal-budget
or independent replication results. No candidate selection on B.

### Verified results

Same existing Mistral-7B-v0.1, WSL2 RTX 4090 GPU 0, batch of 64 histories
of length 64; one held successor per history, 48 scored suffix positions.
Full causal FP32 reference for HARP-Q; frozen llama.cpp Q4_K_M control
confirmed 33/33 GPU layers. These are language-oracle measurements: no
timing, SSD-throughput, end-to-end residency or new generation claim.

| PPL (lower is better) | Scalar W6/30 | Plain V4/30 | Conditional V4/30 | Q4_K_M |
|---|---:|---:|---:|---:|
| Train calibration A (64 windows) | 12.46846 | 12.13459 | 12.12497 | not scored |
| Disjoint replication B (64 windows) | 13.46059 | 13.31330 | not scored | 12.39754 |

* The table fit 117,440,512 four-weight vectors; a disjoint set of the same
  size showed SSE ratio **0.86997**, lower in all 32 matrices. 64,770 of
  65,536 cells had positive fit mass. On A its incremental language gain
  over plain V4 was **−0.0793%** relative PPL; one-sided paired 95% upper
  **+0.1976%**. Reject the extra 528,384-byte table despite local fit.
* Plain V4 vs scalar on A: −2.6777% relative PPL, upper −1.0772%.
  On B: −1.0942%, both halves improved, but only 33/64 window wins;
  upper **+0.5675%**. The prospective replication rule did not pass.
  On B plain V4 vs Q4_K_M was +7.3866%, upper +9.1712%; target ≤+1%.
  These panels share a source (WikiText-2 train), not an independent corpus.
* The first external B run reported peak 4,295,151,616 bytes (184,320
  above 4 GiB, no OOM); it was rejected, not rounded down. Repeated with
  the same 4 GiB hard cap/no swap, a 3.5 GiB reclaim threshold and no
  changed inputs: accepted peak 2,135,699,456. Both 262,144,000-byte
  vocabulary outputs, and the compact Q4 scores, matched the rejected
  run byte-for-byte. Recomputed NLL from raw logits on the WSL host.

| B diagnostic: W4-up/W6-down groups; W8-down groups | Logical optional bytes/token | PPL | Relative PPL vs Q4 | Paired upper 95% |
|---|---:|---:|---:|---:|
| 30; 2 | 422,051,840 | 13.31330 | +7.387% | +9.171% |
| 60; 2 | 834,928,640 | 12.75168 | +2.857% | +4.189% |
| 112; 2 | 1,550,581,760 | 12.45347 | +0.451% | +1.481% |
| 112; 112 | 2,055,208,960 | 12.44196 | +0.358% | +1.396% |

Width 30 exactly reproduced the compact outputs of the separate plain-V4
worker. Going from 60 to 112 groups buys more mean quality; deepening
the last 110 groups at full width buys only another 0.0115 PPL for
504,627,200 bytes. Even full coverage misses the external uncertainty
threshold: a close *mean* at 4.87× the optional cost is not equivalence
at the original budget. A more informative next experiment is to separate
the causal benefit of buying an **up** leaf from buying the **down** leaves,
then test a dependency-valid allocation at the old 92 leaves/layer, not to
buy every leaf. Keep all family and publication promotions closed.

For the WSL root `mistral-conditional-up-v1`, check the
[34-file ledger](evidence/mistral-conditional-up.sha256) with
`sha256sum -c` in that directory. From a source checkout:

```sh
export PYTHONPATH=src:scripts
python scripts/audit_conditional_up.py "$study"
python scripts/audit_conditional_up.py "$study" --replica
python scripts/audit_conditional_up.py "$study" --coverage --raw
```

`--raw` additionally needs the two local Q4 raw runs (not in Git).
The portable Mac replay of the three JSON reports agreed with WSL to
4.45e−16 maximum absolute discrepancy from floating-point rounding.
