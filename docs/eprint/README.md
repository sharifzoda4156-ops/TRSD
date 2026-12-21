# TRSD v0.2 — English IACR ePrint Preprint (T38)

This directory contains the standalone English LaTeX source for the IACR ePrint preprint summarizing stages **T01–T37** of the [TRSD](https://github.com/sharifzoda4156-ops/TRSD) project (tagged at release `v0.2.0`, Apache-2.0 license):

- [`trsd_v02_eprint.tex`](trsd_v02_eprint.tex) — main LaTeX manuscript (IACR ePrint `article` layout, 11pt).
- [`references.bib`](references.bib) — verified BibTeX bibliography.

## Building the PDF

Requires a standard TeX Live installation (`pdflatex`, `bibtex`, and standard packages `amsmath`, `amssymb`, `amsthm`, `booktabs`, `geometry`, `hyperref`, `microtype`, `tabularx`, `xcolor`, `enumitem`).

### Option 1: `latexmk`

```sh
cd docs/eprint
latexmk -pdf -interaction=nonstopmode trsd_v02_eprint.tex
```

### Option 2: `pdflatex` + `bibtex`

```sh
cd docs/eprint
pdflatex -interaction=nonstopmode trsd_v02_eprint.tex
bibtex trsd_v02_eprint
pdflatex -interaction=nonstopmode trsd_v02_eprint.tex
pdflatex -interaction=nonstopmode trsd_v02_eprint.tex
```

### Cleaning build artifacts

Do not commit temporary LaTeX build outputs (`.aux`, `.log`, `.bbl`, `.blg`, `.out`, `.toc`, `.fls`, `.fdb_latexmk`, `.pdf`):

```sh
rm -f docs/eprint/*.aux docs/eprint/*.log docs/eprint/*.bbl docs/eprint/*.blg \
      docs/eprint/*.out docs/eprint/*.toc docs/eprint/*.fls docs/eprint/*.fdb_latexmk \
      docs/eprint/*.pdf
```
