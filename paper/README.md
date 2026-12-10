# Paper draft

`paper.md` is the source. Every number, table and figure is generated from `../research/outputs` so nothing in the results
is typed by hand:

```bash
cd paper
python make_assets.py    # tables (generated/*.md), figures (figures/*.png), numbers (generated/numbers.json)
python build_paper.py    # paper.rendered.md and paper.docx (needs: pip install python-docx matplotlib scipy pandas)
```

The paper reports all 13 target groups (`HIDE` in `make_assets.py` is empty). The public website hides two of them.

## Before submitting
- Verify every reference (title, authors, venue, pages). Giorgi et al. (2025) has an incomplete author list; Dixon (2018),
  Borkan (2019) and the BERT paper are cited from memory.
- Add the BERT mitigation results when the Colab run finishes (`make_assets.py` writes them to `generated/` automatically
  once `research/outputs/mitigation/bert_*.csv` exists; then add the paragraph and update the abstract).
- Finish the literature review (see `../research/LITERATURE.md`). Read Al Kuwatly et al. 2020 in full.
- Check the format your instructor requires; this draft is plain Markdown/Word, not a conference template.
