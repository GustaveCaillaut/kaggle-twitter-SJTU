# Presentation: "Influencer or Observer?"

LaTeX (Beamer, metropolis theme) source of our presentation for the Kaggle
competition *Influencer or Observer? Predicting social roles*. We placed 1st,
with a final private score of 0.862. There are two versions of the deck:

- `presentation_fr.tex` / `presentation_fr.pdf`: the original, in French
- `presentation_en.tex` / `presentation_en.pdf`: the English translation

Both decks share the preamble in `theme.tex`. The diagrams are drawn in TikZ
inside the `.tex` files. The charts are made by `make_figures.py` (matplotlib),
which writes them to `figures/fr/` and `figures/en/`. All chart values are
hard-coded in that script.

## Build

```sh
python make_figures.py          # regenerates figures/fr/*.pdf and figures/en/*.pdf
latexmk -pdf presentation_en.tex
latexmk -pdf presentation_fr.tex
```

If `latexmk` is not available, run `pdflatex` twice on each file instead.
You need pdflatex with the `beamertheme-metropolis`, `pgf`/TikZ, `booktabs`,
`tabularx` and `lm` packages.
