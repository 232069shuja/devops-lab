"""Build the documented sample in this folder from the full Measuring Hate Speech release.

    curl -LO https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech/resolve/main/measuring-hate-speech.parquet
    pip install pandas pyarrow
    python dataset/prepare_sample.py measuring-hate-speech.parquet

It reuses research/common.py, so the sample has the same per-comment aggregation and label the models were trained on.
Annotator ids and demographics are left out.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "research"))
from common import MHS_IDENTITIES, load_mhs  # noqa: E402

ROWS, SEED = 2000, 42


def main(path):
    full = load_mhs(path)
    # keep the full data's share of hateful comments
    sample = full.groupby("toxic", group_keys=False).sample(frac=ROWS / len(full), random_state=SEED).sort_values("id")
    sample = sample.rename(columns={"id": "comment_id", "target": "hate_speech_score", "toxic": "hateful"})
    sample[MHS_IDENTITIES] = sample[MHS_IDENTITIES].astype(int)
    cols = ["comment_id", "comment_text", "hate_speech_score", "hateful", "n_annotators", *MHS_IDENTITIES]
    sample[cols].to_csv(HERE / "sample.csv", index=False, lineterminator="\n")
    summary = {
        "full_comments": len(full), "full_ratings": int(full["n_annotators"].sum()),
        "full_hateful_share": round(float(full["toxic"].mean()), 4),
        "sample_comments": len(sample), "sample_hateful_share": round(float(sample["hateful"].mean()), 4), "seed": SEED,
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
