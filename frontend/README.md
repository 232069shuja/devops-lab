# Margin Notes (frontend)

Angular 21 single-page app: a hate-speech classifier you can read over the shoulder.

- **Read**: type a sentence; words are marked by how hard the model leans on them.
- **Probe**: swap identity terms into one sentence and compare scores (unintended bias, made visible).
- **Findings**: the five-seed comparison of logistic regression vs fine-tuned BERT.

The logistic regression runs in the browser from `model/lr_model.json` (copied in by `npm run sync-model`,
which `start` and `build` call automatically). Optionally point the **Engine** menu at the Flask API in `../backend`
for server-side scoring and BERT.

```bash
npm ci
npm start        # http://localhost:4200
npm test         # parity test: browser scorer vs scikit-learn
npm run build
```
