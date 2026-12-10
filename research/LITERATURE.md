# Is the annotator-group angle novel? A literature check

Date of check: 2026-12-11. Method: web searches (titles and snippets) plus reading abstracts and HTML full texts through
a fetch agent. **Limits:** several PDFs returned unreadable bytes, so for some papers only the abstract (or part of the
body) was read; "no study found" below means "not found in this search", not "does not exist". A proper review (ACL
Anthology and Google Scholar searches, forward citations of Sap 2022 and Goyal 2022) is still needed before submission.

## What already exists

| Paper | What they did | Overlap with ours |
|---|---|---|
| Sap et al., NAACL 2022, *Annotators with Attitudes* | Surveys of 641 US annotators; conservative annotators and those with higher racist-belief scores rated anti-Black language as less toxic. Case study: Perspective API mirrors some groups' ratings. | Same ideology effect, at the **label level** (read from abstract and summaries). No per-group classifiers. |
| Goyal et al., CSCW 2022, *Is Your Toxicity My Toxicity?* | Three rater pools (African American, LGBTQ, neither) rated 25,500 Civil Comments items; **a BERT model per pool**; ROC AUC on three test sets and **BPSN AUC per identity term**. | **Closest prior work.** Differences: pools defined by *identity*, not ideology; no random-split noise control found; no pool balancing or mitigation tested (the authors list none); no false-positive rate by target group; no logistic-regression comparison; run count not reported. Read in full except the last ~20%. |
| Al Kuwatly, Wich, Groh, ALW 2020 | Classifiers trained on balanced subsets labelled by demographically distinct annotator groups, compared statistically; first language, age and education correlate with performance differences. | Same *design* (per-group classifiers). **Only the abstract was read**: dataset, whether ideology was used, and the metrics are unverified. |
| Giorgi et al., ICWSM 2025 (arXiv:2410.07991) | **Same dataset (Measuring Hate Speech)**; annotator-by-target-group bias analysis including political ideology; persona-prompted LLMs. | Label-level only; **no classifier is trained** (per the paper's text as extracted). |
| Kennedy et al. 2020 (the dataset paper) | Item-response-theory model that estimates and removes annotator severity. | Corrects annotator bias inside the score; does not study downstream model bias by annotator group. |
| Others seen in snippets: Davani et al., TACL 2023 (annotator bias propagates to classifiers); Wich et al. 2020 (grouping annotators by agreement graphs); Hettiachchi et al., HComp 2023; Excell & Al Moubayed 2021 (gender representation in annotations; not read); Leisig et al. | Mostly label-level or single-attribute studies. | Context; details not verified. |

## What is left that we can defend (narrowly)

1. **Ideology-split classifiers on Measuring Hate Speech, evaluated by false positives on benign comments about each target group.**
   Not found in this search. (Goyal et al. evaluated per-term BPSN for identity pools on a different dataset; Giorgi et al.
   used this dataset but trained no classifiers.)
2. **A size-matched random-annotator control** to separate real group effects from noise and from the extra raters per
   comment that a larger group provides. Not found in the papers read.
3. **Two model families with multiple seeds and confidence intervals** (logistic regression and BERT, five seeds each).
4. **A balanced-rater-pool mitigation test** (equal weight for liberal and conservative raters). Goyal et al. tested no
   mitigation; searches found no direct test of balanced ideological rater pools on classifier bias.

## What we must not claim
- That annotator-group-trained classifiers differing is a new finding (Goyal 2022 and Al Kuwatly 2020 did this).
- That annotator ideology shifts labels is new (Sap 2022; Giorgi 2024 on this dataset).
- That nothing like our experiment exists. Say "we did not find" and cite what was searched.

## To do before writing the paper
- Read Al Kuwatly et al. 2020 in full (dataset, attributes, metrics) and the tail of Goyal et al. 2022.
- Search forward citations of Sap 2022 and Goyal 2022; search ACL Anthology and Google Scholar for "rater pool",
  "annotator ideology" with "classifier", "balanced annotators", and Measuring Hate Speech.
- Check Excell & Al Moubayed 2021 (gender-balanced annotation) for any mitigation overlap.
