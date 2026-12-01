# Outcome-blind Mistral domain-transfer roster

The previous WikiText test file is exhausted at article level. Before
computing any Mistral score on WMT, freeze two disjoint collections from
the **already local** WMT24++ en→de file. A count-only inventory (no
model) found 266 distinct eligible 65-ID prefixes in 131 documents. WMT
has been used for Marian translation, so this is **not** a never-used
project dataset or a test of pretraining contamination.

Use only the English source, document/segment IDs, domain and publisher's
bad-source flag. No translations, model outputs or Marian results. With
the pinned Mistral tokenizer, no BOS/EOS, use positions 0..64 of a single
natural segment. Never concatenate sentences. Sort documents, then their
eligible segments, by SHA-256 with fixed salts. Admit at most one row per
document; skip segments sharing any contiguous 12 IDs with previously
admitted rows or with the 64 Mistral development and two 512-row external
Mistral panels. These guards cover these **three panels**, not all text
the model may have seen. Do not redraw or change salts on shortfall.

First 64 documents form a domain-transfer screen; every remaining eligible
document goes into a separate reserve (require ≥48). Keep texts, token
arrays and document identifiers off Git. No quality score is part of
freezing. A deployment result needs actual streamed histories; dense
or layer-major scores alone cannot establish speed or actual SSD traffic.
Do not open the reserve for model selection. At this stage no reserve
test has been run or approved as a substitute for a final publication set.

## Frozen roster and prospective screen

WSL's offline roster builder admitted 131 distinct documents from 998
publisher rows (960 unflagged, nonempty). It opened no score files or
model weights. These are counts of documents, **not** counts of independent
tokens. Sources, ordered token IDs and document keys remain on WSL only.

| Split | Speech | News | Literary | Social | Total |
|---|---:|---:|---:|---:|---:|
| Screen | 44 | 10 | 5 | 5 | 64 |
| Reserve | 53 | 7 | 3 | 4 | 67 |

Before any Mistral score on these documents, fix the following screen:

1. Use only the sealed 64-document **screen**. Compare the exact original
   MC1 and W4 gate-fit artifacts from the [physical qualification](MISTRAL_GATE_HISTORY.md)
   and the same resident llama.cpp Q4_K_M. No refit or per-document
   placement changes. Run identical 16-token prefill + 48 teacher-forced
   decode histories; the scorer, not the model worker, sees the final label.
2. Primary endpoint: per-document mean target NLL on the 48 decode
   targets (zero-based labels 17..64), equal weight per document, 3,072
   paired targets total. Report both fit-minus-original and fit-minus-Q4.
   Resample paired **documents**, not tokens (NumPy PCG64 seed 620478,
   10,000 draws of 64 with replacement; linear 95th percentile).
   Advance only if both one-sided upper bounds are strictly below their
   margins: 0 nat versus original and log(1.01) versus Q4. If either
   fails, report it without adjusting the margin or opening the reserve.
3. Label layer-major quality comparisons as numerical only. Claim actual
   file/H2D traffic only from a live compressed run. This speech-heavy
   English source panel cannot establish general quality, a translation
   score, or equal-memory latency versus the resident baseline.

At freeze time **neither split had a Mistral score**. WSL path:
`deployment32-v1/gate-scale-v1/document-reserve-v1/`. Verify `seal.json`,
`screen.json` and `reserve.json` against the [published hashes](evidence/mistral-gate-history.sha256).
Do not mount the reserve when implementing or scoring the screen.

### Physical spot check (fixed before inspecting any screen score)

Use the first and last documents of the frozen order, indices 0 and 63,
irrespective of the 64-document result. Run original/fit on 0, fit/original
on 63 in four fresh 2 GiB/no-swap workers. Give the launcher only the
64-input-ID wire (SHA-256
`869d1f53d4031377925f0d49315ab4f9bbc1681f9c68f90461a0186844c99ae7`).
Check actual logits, selected pages, CUDA KV and file/H2D counters with the
same gates as the [incremental development qualification](MISTRAL_GATE_HISTORY.md).
Do not treat these two documents as extra independent samples or let their
results change the primary 64-document decision. The other 62 histories
are numerical comparisons, not direct file-traffic measurements.

### WSL run and recovery

Three one-shot WSL user services operate in order. Do not restart a
service just because the SSH session ended. Query
`systemctl --user show <service> -p ActiveState -p MainPID -p Result`.
Check the current process or its terminal artifacts; an empty destination
or a process waiting on its predecessor is not a result. All paths below
are relative to `deployment32-v1/gate-scale-v1/`.

| Service | Work directory | Evidence |
|---|---|---|
| `harpq-mistral-document-transfer-v1` | `document-transfer-v1/` | `supervisor.log`; Q4, original, fit each publish `result.json` |
| `harpq-mistral-document-audit-v1` | `document-transfer-audit-v1/` | `audit.log`; the 64-document decision is `out/verified.json` |
| `harpq-mistral-document-spots-v1` | `document-spots-v1/` | `supervisor.log`; the four physical checks have their own `out/verified.json` |

The Q4 worker repeats the last and first document after its forward sweep;
their raw logits must exactly reproduce, without adding samples to the
decision. The CPU audit re-authenticates each raw output, checks GPU
placement and all recorded KV lengths, reconstructs the ranked page bands
and computes every target NLL twice. The spots wait for the primary
evidence, not for a favorable verdict. The [source and input receipts](evidence/mistral-document-transfer.sha256)
also pin a backward-compatibility replay of the prior four-history report:
the refactored physical verifier reproduced its SHA-256 unchanged.

The primary report includes 192 document-level mean losses but no text or
IDs. After verifying/copying this compact report, a second machine can
reproduce the decision with
`PYTHONPATH=src python scripts/replay_mistral_document_bounds.py verified.json SHA256`.
This check starts from the printed means, uses the registered PCG64 draws
and independent scalar sums, sorting and percentile interpolation. It
checks the published bounds and joint verdict; it does not replace raw-logit
verification on WSL.

The resident Q4_K_M control completed: 64 unique documents and the two
endpoint repeats. An additional read-only pass recomputed all 66 raw-logit
hashes and input-wire hashes and checked the loader's 33/33 placement in
each record. Both repeated histories produced bit-identical logits. This
qualifies the **control only**, not the HARP-Q quality gate.

## Result: Q4 tolerance passes; calibration superiority does not

All three methods completed all 64 source documents and 3,072 matched
decode targets. Roster and model-input hashes match the freeze. The WSL
replay checked all 262,144 HARP-Q position/layer page lists, the recorded
KV history lengths and Q4 rank-0 placement on one RTX 4090. Independent
target NLL reductions differed by at most 7.32e−13 nat. A Mac replay of
the 192 exported document means reproduced both bounds and the joint
decision. These are matched-history quality measurements, not speeds.

| Calibrated HARP-Q minus comparator | Mean paired NLL (nat) | Relative PPL | One-sided 95% upper (relative PPL) | Documents improved | Gate |
|---|---:|---:|---:|---:|---|
| Original MC1 | +0.000954 | +0.095% | +0.550% | 31/64 | Fail: upper must be <0% |
| Resident llama.cpp Q4_K_M | −0.003897 | −0.389% | +0.285% | 35/64 | Pass: upper must be <1% |

Descriptive suffix PPLs were 11.7488 original, 11.7600 calibrated and
11.8060 Q4. The calibrated point estimate against Q4 is favorable, but
its upper bound crosses zero: this is evidence of the registered
**non-inferiority margin on this panel**, not superiority over Q4.
The previously observed development improvement over original did not
transfer. **Joint result: stop this W4 calibration as a promoted default;
do not open the reserve or re-fit to the 64 screen documents.** This
does not reject the just-in-time loading mechanism or establish
equal-memory speed on any architecture. The two physical checks examine
fidelity and traffic only and cannot reverse this decision.

## Physical spot checks: completed

On WSL2 RTX 4090 GPU 0, replayed the two preselected endpoint documents
(roster positions 0 and 63) through the full model in four separate
2 GiB host-budget, no-swap sessions: original and calibrated W4 for
each. O_DIRECT reads into pinned RAM supplied the GPU; active KV stayed
on device. Across the four 16-prefill + 48-decode histories, all 8,192
position/layer page sets matched their numerical references (seven
ordering-only differences). All 256 top tokens matched; worst positional
logit RMS was 1.405e−5 and worst per-session suffix NLL MAE 8.85e−7 nat.
These are 192 physical decode executions, **zero additional independent
quality targets**.

| Actual transfer in all four sessions | Framed file bytes read | RAM→GPU bytes |
|---|---:|---:|
| Whole 16-token prefill, per session | 5,902,041,088 | 5,788,270,592 |
| Per decode step | 3,475,251,200 | 3,803,717,632 |

These are logical file reads and device transfers, not NAND traffic or a
latency benchmark. The [verified report and extent-ledger hashes](evidence/mistral-document-transfer.sha256)
are under `gate-scale-v1/document-spots-v1/out/` on WSL.
