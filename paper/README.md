# Paper

- `Journal_Manuscript.pdf`: the compiled manuscript
- `ieee/`: LaTeX source (`paper.tex`, `references.bib`, `figures/`), IEEE journal format. Upload this folder to Overleaf, or run `latexmk -pdf paper.tex`
- `paper.md`: the text. `build_paper.py` turns it into LaTeX and Word, so edit this file, not `paper.tex`

```bash
pip install matplotlib python-docx
python make_diagrams.py   # framework and architecture figures
python build_paper.py     # ieee/paper.tex, paper.docx, paper.rendered.md
```

Research numbers come from `generated/numbers.json` (written by `make_assets.py` from the training outputs); deployment
numbers come from `generated/devops.json`, with the raw output in `../docs/evidence/`.

## Before submitting to a journal

- Read the works cited in Related Work in full. The 15 added in December 2026 were checked against their arXiv records
  and abstracts only, and Al Kuwatly et al. (2020) was read only as an abstract.
- Replace arXiv entries in `references.bib` with the published versions where they exist.
- Confirm the affiliation line (`AFFILIATION` in `build_paper.py`) and the target journal.
- The balancing test was run with logistic regression only. The BERT version needs a GPU; see `research/mitigation_experiment.py`.
