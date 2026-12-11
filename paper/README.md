# Paper draft

`paper.md` is the source. Every number, table and figure is generated from `../research/outputs` so nothing in the results
is typed by hand:

```bash
cd paper
python make_assets.py    # tables (generated/*.md), figures (figures/*.png), numbers (generated/numbers.json)
python build_paper.py    # ieee/paper.tex, paper.docx and paper.rendered.md (needs: pip install python-docx matplotlib scipy pandas)
```

The paper reports all 13 target groups (`HIDE` in `make_assets.py` is empty). The public website hides two of them.

## Before submitting
- References checked against search results: Giorgi et al. (authors), Borkan et al., Dixon et al. (pages), Sap et al., Goyal et al.,
  Al Kuwatly et al. Still worth a final check: Devlin et al. (BERT) and Khan; download counts of pages/venues from the originals.
- The balancing (mitigation) test was run with logistic regression only: the Colab GPU quota ran out before the BERT version
  finished. To add it, run `research/mitigation_experiment.py run --backend bert --seeds 42 43 44` on a GPU, put the CSVs in
  `research/outputs/mitigation/`, rerun `make_assets.py` and `build_paper.py`, and write the BERT paragraph (the `<!--bert-->`
  block in `paper.md` then appears automatically).
- Finish the literature review (see `../research/LITERATURE.md`). Read Al Kuwatly et al. 2020 in full.
- Check the format your instructor requires; this draft is plain Markdown/Word, not a conference template.

## IEEE format
- `ieee/paper.tex` uses the standard `IEEEtran` conference class (two columns, numbered citations, Roman-numeral
  sections). Upload the whole `ieee/` folder to Overleaf (or compile with `pdflatex` twice). No LaTeX compiler was available
  where it was generated, so it has been linted (balanced braces and environments, ASCII only, all citations present) but
  **not compiled**; expect to fix small things on first compile.
- `paper.docx` is a two-column Word approximation of the IEEE look (Times, Roman headings, wide tables in a single-column
  band). If sir requires the official Word template, paste the text into it.
- The affiliation line is empty: set `AFFILIATION` in `build_paper.py`.
