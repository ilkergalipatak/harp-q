# Next deployment check: do two independent workers keep generating the same text?

Prospective protocol, not a result. Frozen before reading the complete
eight-window sentinel verdict. Teacher forcing feeds the corpus token even
when the worker would choose a different one. It cannot establish that
two independently generating models will follow the same history.

Use the first 16 IDs of **row 128** of each sealed WikiText and Shakespeare
panel. Neither prompt is a row-zero diagnostic or a sentinel row. No loss,
stability margin or generated output selected it. Work only on WSL2 GPU 0
with the existing Mistral packs. No new weights, text, criterion or policy.

- Give each worker only its prompt and a horizon of **16 greedy emissions**
  (or EOS, which counts as an emission). Each worker feeds back its own
  previous top-1; no dense pages, predictions, golden continuations or oracle
  logits in the physical worker. No partial or repeated output on timeout.
- Run one independent dense quantized reference per source at 4 GiB.
  Use a 16-token prefill and subsequent length-one CUDA calls with **its own
  GPU KV**, not a retrospective dense forward on growing or final sequences.
  Save actual logits and choices at each call. In particular, the older
  `qlayer_oracle.py:own_control` asserts that rerunning later shapes cannot
  change a prior greedy prediction; that assumption is not this reference.
- Run the actual streamed layerwise worker at both 2 and 4 GiB, zero swap,
  fresh slots, normal 59-band selector. Host order: WikiText 2 GiB,
  Shakespeare 4 GiB, WikiText 4 GiB, Shakespeare 2 GiB. Keep all scopes,
  parent-observed READY/TOKEN events, ranked pages, file/H2D bills and
  32,000 logits per position. Require byte-identical outputs and choices
  across the two host limits for each source.
- For physical versus dense, compare the full 16-token prompt and each
  subsequent position **only while the consumed token prefixes coincide**.
  Include the score row that first predicts different next IDs. Report
  common emitted-prefix length, first different prediction or EOS, token IDs,
  dense top-two margin there, and exact compared position count. Never compare
  later logits as if the inputs were still the same. Report separately:
  identical generated continuations; the existing strict numerical/page-set
  gate on the comparable prefix; and whether both workers reached the same
  stop reason. A successful shorter prefix is not full equivalence.
- Do not infer translation quality, task accuracy, average latency, full-panel
  PPL, NAND bytes or total-client VRAM from this small free-generation test.
  The dense64 fixed-history gate and any earlier failures remain unchanged.

If all four physical arms reach horizon, their logical file traffic under
the last verified geometry is at most **178.8 GB total** (four prefills plus
15 decode steps per arm), excluding dense workers and OS overhead. This
bounded generation check is distinct from the much larger published-panel
quality replication and from native matched-cap timing against llama.cpp.

## Result: both prompts kept the same 16-token continuation at both RAM limits

All six independent workers finished on WSL2/ext4, RTX 4090 GPU 0 (driver
610.88, batch one, no swap or OOM). Both dense references and all four
streaming workers stopped at the horizon, not EOS. No corpus continuation
was supplied. Each comparison covered 31 consumed positions: 16 in the
prompt and the first 15 self-fed emissions. The 16th emission was compared
but not fed back. The dense rolling reference read 5,396,496,384 weight-file
bytes on each of its 16 forwards and kept its own growing CUDA KV.

| Source | Emitted IDs matching the dense quantized reference, per RAM budget | Worst absolute logit error | Worst relative row-norm error | Changed page sets / rankings |
| --- | ---: | ---: | ---: | ---: |
| WikiText | 16/16 | 0.00001729 | 0.00000105 | 0 / 0 |
| Shakespeare | 16/16 | 0.00004340 | 0.00000234 | 0 / 0 |

Errors rounded up. All 32,000 scores and all 32 ranked layer decisions
were checked at each comparable position. Within each prompt, the two
streaming host budgets produced **bit-identical FP32 logits and ordered
page IDs**. This is stronger than matching the output text; it does not
mean the dense and physical logits were bit-identical.

| Host budget | Logical file bytes / subsequent forward | Weight H2D bytes / subsequent forward | Peak physical-worker cgroup bytes (higher of two prompts) |
| --- | ---: | ---: | ---: |
| 2 GiB | 3,475,251,200 | 3,803,717,632 | 2,049,867,776 |
| 4 GiB | 1,697,128,448 | 3,803,717,632 | 3,749,588,992 |

Each physical prefill requested 5,902,041,088 file bytes and 5,788,270,592
H2D bytes; each then ran 15 single-token forwards. More base packets
could stay in host RAM at 4 GiB, reducing decode file reads by **51.2%**
without changing H2D or model output. Logical file bytes do not measure
NAND traffic. Each physical worker peaked at 1,723,858,944 bytes **reserved
by PyTorch**; this does not establish a whole-client GPU cap.

Replay: `PYTHONPATH=src:scripts python scripts/audit_free_generation.py
STUDY LEDGER_SHA CONFIRMATION ANCHOR_PACK_MANIFEST`. Worker `e1f8988`,
auditor `40acabf`, WSL `qconfirm.935ocF/free16-v1`. The Mac replayed the
24 JSON receipts and six score/selection archives against the sealed
prompts, historical traffic controls and full weight index. Its report was
byte-identical to the WSL report; see [artifact hashes](evidence/mistral-free-generation.sha256).
These are **two** distinct prompts, not four independent samples, and the
reference is quantized HARP, not BF16 or llama.cpp. This does not overturn
the [previous WikiText fixed-history failure](MISTRAL_TEACHER64.md) or
establish population-level quality or faster generation than Q4_K_M.
