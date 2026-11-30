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
