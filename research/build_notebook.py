"""Builds a self-contained Colab notebook (code embedded) -> colab_hate_speech_bias.ipynb.
Self-contained means you can share it via Drive/link with no repo needed."""
import json
from pathlib import Path

here = Path(__file__).parent
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip().splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip().splitlines(True)}
def module(name):
    return code(f"%%writefile {name}\n" + (here / name).read_text())

cells = [
    md("""# Hate speech detection + unintended identity bias: TF-IDF/LR vs fine-tuned BERT
Dataset: **Measuring Hate Speech** (UC Berkeley D-Lab, CC-BY-4.0): 135,556 annotation rows, 143 features, 39,565 unique comments.
Method follows Khan (2023, arXiv:2311.04789): LR baseline vs BERT with weighted loss, plus bias metrics.

Runtime -> Change runtime type -> **GPU** (T4 is enough). No accounts or API keys needed."""),
    code("!pip -q install transformers pyarrow"),
    md("## 1. Download the dataset (public, no login)"),
    code("""!mkdir -p data
!curl -sL -o data/measuring_hate_speech.parquet "https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
!ls -la data
DATA = "data/measuring_hate_speech.parquet"
import pandas as pd; d = pd.read_parquet(DATA); print(d.shape)"""),
    md("## 2. Code (same files as the `research/` folder of the repo)"),
    module("common.py"), module("bias_metrics.py"), module("train_lr.py"),
    module("train_bert.py"), module("evaluate.py"), module("test_metrics.py"),
    code("!pip -q install pytest && python -m pytest -q test_metrics.py"),
    md("## 3. Baseline: TF-IDF + Logistic Regression (seconds)"),
    code("!python train_lr.py --data $DATA --out outputs"),
    md("""## 4. Fine-tune BERT with weighted loss
About 31k training comments: 3 epochs takes roughly 10-15 min on a T4. Weighted loss uses the neg/pos ratio (override with `--pos-weight`)."""),
    code("!python train_bert.py --data $DATA --out outputs --epochs 3 --batch-size 32"),
    md("## 5. Compare models (accuracy, F1, AUC, bias metrics)"),
    code("!python evaluate.py --data $DATA --preds lr=outputs/lr_test_preds.csv bert=outputs/bert_test_preds.csv --out outputs"),
    md("## 6. Download results"),
    code("""import shutil
shutil.make_archive("results", "zip", "outputs", ".")
from google.colab import files
files.download("results.zip")"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 5}
(here / "colab_hate_speech_bias.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote colab_hate_speech_bias.ipynb with", len(cells), "cells")
