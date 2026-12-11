# Hate-speech classification and identity bias

Shuja Ul Rehman (232069), BSSE-F23-A. A replication-and-extension project: pick a dataset, find a paper that uses it,
retrain its models, find a gap, write it up.

- **Base paper:** Khan (2023), *Determination of toxic comments and unintended model bias minimization using Deep
  learning approach*, [arXiv:2311.04789](https://arxiv.org/abs/2311.04789): TF-IDF + logistic regression vs fine-tuned BERT.
- **Dataset:** [Measuring Hate Speech](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech) (UC Berkeley
  D-Lab, CC BY 4.0): 135,556 annotator ratings, 143 columns, 39,565 comments, annotator demographics included.
  Chosen after the Jigsaw competition data turned out to be gated behind Kaggle's rules acceptance.
  Dataset paper: Kennedy et al. (2020), [arXiv:2009.10277](https://arxiv.org/abs/2009.10277).
- **Live demo:** <https://232069shuja.github.io/devops-lab/> (logistic regression runs in your browser).

## What we found so far

Five runs (each with its own split and seed), 95% intervals across runs. Details in [`research/RESULTS.md`](research/RESULTS.md).

| | Logistic regression | BERT |
|---|---|---|
| Accuracy | 0.781 | 0.812 |
| ROC-AUC | 0.846 | 0.883 |
| Final bias score | 0.838 | 0.881 |

BERT is better on every aggregate metric, by far less than the paper's 57.1% vs 89%. A first single-run hint that BERT
is worse for white and Christian targets did not survive five seeds and is retracted in `RESULTS.md`.
**Who labels matters.** Models trained on conservative annotators' labels flag about 6-7 points more benign comments about
white people and Christians than models trained on liberal annotators' labels, for both logistic regression and BERT,
while random annotator splits show no such gap ([`research/RESULTS_annotator.md`](research/RESULTS_annotator.md)).

## Layout

```
model/       lr_model.json (exported logistic regression) and golden.json (scikit-learn's own outputs for testing)
backend/     Flask API: /health, /predict, /probe. Pure-Python scoring from model/; BERT optional (see below)
frontend/    Angular app "Margin Notes": Read, Probe, Findings. Deployed to GitHub Pages
research/    training, bias metrics, multi-seed evaluation, annotator experiment, Colab notebook
```

## Run it

```bash
# API (Python 3.12+)
pip install -r backend/requirements.txt
python -m pytest -q backend/tests        # includes parity with scikit-learn
python backend/app.py                    # http://127.0.0.1:5000

# Frontend (Node 22.18+)
cd frontend && npm ci && npm test && npm start   # http://localhost:4200
```

The site is deliberately plain: one typeface, one accent colour, light or dark following your system, and motion only
where it explains something (the dots re-sorting, the score bar). It respects `prefers-reduced-motion`.

The site needs no server: the logistic regression is re-implemented in TypeScript and verified against scikit-learn
(`npm test`, same 25 golden cases as the backend tests). Use the **Engine** menu to score through the Flask API instead.

**BERT** (about 420 MB) is not in git. After training with `research/train_bert.py`, put the output directory at
`backend/models/bert/` (or set `BERT_DIR`), run `pip install -r backend/requirements-bert.txt`, and the API loads it.

## Run with Docker

```bash
git clone https://github.com/232069shuja/devops-lab.git && cd devops-lab
docker compose build          # build the two images (backend, frontend)
docker compose up -d          # start them in the background
```

- Site: http://localhost:8080  (the logistic regression runs in your browser)
- API: http://localhost:5000/health
- Stop: `docker compose down`
- Ports already in use? `BACKEND_PORT=5055 FRONTEND_PORT=8085 docker compose up -d` (then set the API address in the site's Engine menu if you use the server engine)
- Build and start in one step: `docker compose up -d --build`

Optional BERT engine (needs the 418 MB weights in `backend/models/bert/`, which are not in git):
`docker compose -f docker-compose.yml -f docker-compose.bert.yml up -d --build`

## Research code

```bash
cd research && pip install -r requirements.txt
python train_lr.py --data data/measuring_hate_speech.parquet     # baseline
python train_bert.py --data data/measuring_hate_speech.parquet --epochs 3   # needs a GPU; see colab_hate_speech_bias.ipynb
python aggregate.py --data data/measuring_hate_speech.parquet --seeds 42 43 44 45 46
python export_lr.py --data data/measuring_hate_speech.parquet --out ../model
```

Data and model outputs are gitignored; download the parquet from the Hugging Face link above.

## CI/CD

`CI` runs backend tests and the frontend parity test and build on every push and pull request.
`Deploy to GitHub Pages` rebuilds and republishes the site on every push to `main`; a failing parity test blocks the deploy.

## Ethics

A research prototype, not a moderation tool. The training data contains offensive language, labels reflect the views of
the people who annotated them, and a high score means resemblance to comments they called hateful, not proof that a text is.
