PYTHON ?= python3
TEX ?= pdflatex
BIBTEX ?= bibtex
MAIN = harpq_arxiv
TARBALL = harpq_arxiv_submission.tar.gz

.PHONY: all assets pdf arxiv-tarball clean

all: assets pdf

assets:
	$(PYTHON) ../scripts/build_paper_assets.py --repo-root .. --paper-dir .

pdf: assets
	$(TEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex
	$(BIBTEX) $(MAIN)
	$(TEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex
	$(TEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex

arxiv-tarball: assets
	rm -f $(TARBALL)
	tar -czf $(TARBALL) \
		$(MAIN).tex \
		references.bib \
		figures/fig1_small_pc_memory_pareto.pdf \
		figures/fig2_deepseek70b_ssd_wall.pdf \
		figures/fig3_mistral_context_and_compact_rht32.pdf \
		figures/fig4_granite_zerostall_moe.pdf \
		tables/tab_portfolio.tex \
		tables/tab_gptoss120b.tex \
		tables/tab_g72_spec.tex \
		tables/tab_mistral.tex \
		tables/tab_glm53_744b.tex
	@echo "Built arXiv upload archive: paper/$(TARBALL)"

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).pdf $(TARBALL)
