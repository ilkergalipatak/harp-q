# HARP-Q Academic Manuscript (`paper/`)

This directory contains the complete, self-contained LaTeX arXiv source package for:

> **HARP-Q: Hierarchy-Aware Residual Progressive Quantization for Zero-Host-RAM-Mirror Frontier LLM Execution on Consumer GPUs**

Every figure and table is deterministically generated from HARP-Q's sealed SHA-256 evidence ledgers (`docs/evidence/g61_g63..g73_*.sha256`) with zero external plotting dependencies (`scripts/build_paper_assets.py`).

## Contents

- `harpq_arxiv.tex` — Two-column publication manuscript (standard TeXLive / Overleaf / arXiv packages only).
- `references.bib` — Complete BibTeX bibliography (`IEEEtran`).
- `figures/` — Publication-ready vector `.pdf`, vector `.svg`, and 2× preview `.png` plots:
  - `fig1_small_pc_memory_pareto.{pdf,svg,png}` — `Qwen3-Coder-30B-A3B` vs. Colibri v2.4.0 (G68) + `gpt-oss:120b` 4–20 GB VRAM sweep (G73).
  - `fig2_deepseek70b_ssd_wall.{pdf,svg,png}` — Dense 70.6B SSD-wall breakdown (G69–G72) + G71 SwiGLU granularity proof.
  - `fig3_mistral_context_and_compact_rht32.{pdf,svg,png}` — Pure C++ `harpq_run` vs. `llama.cpp FA1` across `d=16..2048` (G67) + `Qwen3-1.7B` `HQSP0002` `RHT-32` vs. Colibri (G65-C).
  - `fig4_granite_zerostall_moe.{pdf,svg,png}` — Vertical × Horizontal zero-stall progressive MoE vs. static-slab offload on `Granite-3.1-1B-A400M` (G66).
- `tables/` — Auto-generated `\input`-ready LaTeX tables:
  - `tab_portfolio.tex` — Full 11-model portfolio (1.24B–116.8B live + 744B `GLM-5.3` parity-verified / G74 queued).
  - `tab_gptoss120b.tex` — Full 15-run `gpt-oss:120b` 4–20 GB VRAM sweep at `0.241–0.242 GB` Host RSS (G73).
  - `tab_g72_spec.tex` — 100%-lossless `1B/8B -> 70B` open-ended speculative streaming (G72).
  - `tab_mistral.tex` — `Mistral-7B` 800-Q accuracy, 20/20 passkey, and 5-depth pure C++ decode vs. `llama.cpp` (G61, G67).

## Building Locally / Uploading to Overleaf or arXiv

1. **Regenerate all vector figures & tables (zero pip deps):**
   ```sh
   python3 scripts/build_paper_assets.py
   ```
2. **Compile PDF (requires TeXLive `pdflatex` + `bibtex`, or upload to Overleaf):**
   ```sh
   cd paper && make pdf
   ```
3. **Create a clean arXiv submission archive:**
   ```sh
   cd paper && make arxiv-tarball
   ```
   Upload `paper/harpq_arxiv_submission.tar.gz` directly to arXiv or Overleaf (note: arXiv prefers `.bbl` included if BibTeX isn't run server-side; run `make pdf` first and include `harpq_arxiv.bbl` if submitting directly to arXiv).

## Pending G74 Slot (`GLM-5.3 744B`)

`GLM-5.3 (744B)` `HQGLM001` mathematical parity against HuggingFace `GlmMoeDsaForCausalLM` and real Shard-1/2 `IQ4_XS` packing are verified and reported honestly in Section 5.4 and Table 1. Live 16 GB / 24 GB VRAM throughput numbers are explicitly marked pending Gate G74 and never extrapolated; once the automated post-download benchmark finishes, updating `tab_portfolio.tex` and Section 5.4 requires editing only `scripts/build_paper_assets.py` and `harpq_arxiv.tex`.
