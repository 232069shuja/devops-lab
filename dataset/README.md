# Dataset

A 2,000-comment sample of **Measuring Hate Speech** (UC Berkeley D-Lab, CC BY 4.0), the corpus used in this research.

> **Content warning:** the comments include slurs and hateful language. They are research data, not our views.

- Source: <https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech>
- Paper: Kennedy et al. (2020), [arXiv:2009.10277](https://arxiv.org/abs/2009.10277)
- Changes from the source: ratings aggregated to one row per comment, a stratified random sample taken, annotator ids and
  demographics removed

| | Full corpus | `sample.csv` |
|---|---|---|
| Comments | 39,565 | 2,000 |
| Annotator ratings | 135,556 | aggregated |
| Hateful share | 26.2% | 26.2% |

The sample is for inspection and reproducing the preprocessing. The published models were trained on the full corpus.

## Data dictionary (`sample.csv`)

| Column | Type | Meaning |
|---|---|---|
| `comment_id` | integer | Comment id in the source corpus |
| `comment_text` | text | The comment |
| `hate_speech_score` | float | Published score, adjusted for annotator severity. Higher is more hateful |
| `hateful` | 0/1 | Training label: 1 when `hate_speech_score` is above 0.5 |
| `n_annotators` | integer | Number of people who rated the comment |
| `target_<group>` | 0/1 | 1 when at least half of the annotators said the comment is about that group |

## Rebuild it

`prepare_sample.py` contains the commands. It uses the same loader as training (`research/common.py`) and seed 42.
`summary.json` records the counts it produced.
