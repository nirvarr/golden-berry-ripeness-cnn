# Build the MDPI Processes manuscript.
#
#   make          -> build goldenberry.pdf
#   make clean    -> remove build artefacts (keeps the PDF)
#   make distclean-> remove build artefacts and the PDF
#
# Requires a TeX distribution with pdflatex + bibtex (TeX Live / MacTeX).
# On Overleaf none of this is needed: just set the compiler to pdfLaTeX.

MAIN = goldenberry

$(MAIN).pdf: $(MAIN).tex references.bib
	pdflatex -interaction=nonstopmode $(MAIN).tex
	bibtex   $(MAIN)
	pdflatex -interaction=nonstopmode $(MAIN).tex
	pdflatex -interaction=nonstopmode $(MAIN).tex
	@echo
	@echo "Built $(MAIN).pdf. Checking for unresolved references..."
	@! grep -q "Warning.*undefined" $(MAIN).log || \
	  echo "  WARNING: unresolved references remain - check $(MAIN).log"

.PHONY: clean distclean
clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out \
	      $(MAIN).spl $(MAIN).fls $(MAIN).fdb_latexmk *.log

distclean: clean
	rm -f $(MAIN).pdf
