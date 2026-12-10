# Results: TF-IDF + Logistic Regression vs fine-tuned BERT (weighted loss)

Dataset: Measuring Hate Speech (UC Berkeley D-Lab), aggregated to 39,565 comments. Label: hate_speech_score > 0.5 (26.2% positive).
Each seed (42-46) gives a different 80/10/10 comment split AND a different training seed. Test set ~3,956 comments per seed.
BERT: bert-base-uncased, 3 epochs, batch 32, lr 2e-5, max_len 128, loss weight neg/pos (~2.8), Colab T4.
Reproduce: python aggregate.py --data data/measuring_hate_speech.parquet --seeds 42 43 44 45 46
(Prediction CSVs per seed are in outputs/seed*/; BERT weights not downloaded.)

## Conclusions after 5 seeds
- BERT beats LR on every aggregate metric with 95% CIs excluding 0 (accuracy +3.1 pts, AUC +0.037, final bias score +0.043).
  The gap is much smaller than the original paper's reported 57.1% vs 89% accuracy.
- BERT's BPSN AUC is significantly higher for 12 of 13 target groups (all but white), i.e. fewer benign comments
  about a group are scored above toxic ones.
- RETRACTED from the single-seed run: the claim that BERT is worse than LR for white/Christian targets does NOT hold.
  dFPR white = +0.007 +/- 0.026, Christian = +0.008 +/- 0.021 (CIs include 0; BERT>LR in only 2/5 and 3/5 seeds).
- Weaker, still open: BERT's false-positive reduction is significant for Muslim, Jewish, women, Black, Middle Eastern and gay
  targets but not for white, Christian, men, Asian, Latinx, lesbian or immigrant targets.


## Overall
| metric | LR | BERT | BERT - LR (paired) |
|---|---|---|---|
| accuracy | 0.7807 +/- 0.0065 | 0.8121 +/- 0.0118 | 0.0314 +/- 0.0112 |
| f1 | 0.6364 +/- 0.0077 | 0.6842 +/- 0.0123 | 0.0478 +/- 0.0133 |
| overall_auc | 0.8458 +/- 0.0090 | 0.8827 +/- 0.0076 | 0.0370 +/- 0.0106 |
| pm_subgroup_auc | 0.8353 +/- 0.0050 | 0.8801 +/- 0.0111 | 0.0448 +/- 0.0129 |
| pm_bpsn_auc | 0.8572 +/- 0.0088 | 0.8923 +/- 0.0093 | 0.0351 +/- 0.0121 |
| pm_bnsp_auc | 0.8143 +/- 0.0110 | 0.8672 +/- 0.0086 | 0.0529 +/- 0.0129 |
| final_bias_score | 0.8381 +/- 0.0071 | 0.8806 +/- 0.0070 | 0.0425 +/- 0.0109 |
| overall_fpr | 0.1984 +/- 0.0059 | 0.1714 +/- 0.0135 | -0.0270 +/- 0.0161 |
| max_identity_fpr | 0.2930 +/- 0.0294 | 0.2346 +/- 0.0253 | -0.0583 +/- 0.0297 |

## Per identity: FPR and BPSN AUC, BERT minus LR (paired across seeds)
Positive FPR diff = BERT flags MORE benign comments than LR. Bold = 95% CI excludes 0.
| identity | FPR LR | FPR BERT | dFPR (BERT-LR) | BPSN LR | BPSN BERT | dBPSN | seeds BERT FPR>LR |
|---|---|---|---|---|---|---|---|
| target_race_black | 0.189 | 0.171 | **-0.018 +/- 0.018** | 0.856 | 0.885 | **+0.030 +/- 0.015** | 0/5 |
| target_race_white | 0.145 | 0.152 | +0.007 +/- 0.026 | 0.877 | 0.888 | +0.012 +/- 0.014 | 2/5 |
| target_race_asian | 0.101 | 0.094 | -0.007 +/- 0.029 | 0.912 | 0.931 | **+0.019 +/- 0.012** | 2/5 |
| target_race_latinx | 0.137 | 0.118 | -0.019 +/- 0.048 | 0.880 | 0.914 | **+0.033 +/- 0.023** | 2/5 |
| target_race_middle_eastern | 0.161 | 0.143 | **-0.018 +/- 0.018** | 0.869 | 0.899 | **+0.030 +/- 0.016** | 0/5 |
| target_religion_muslim | 0.184 | 0.139 | **-0.045 +/- 0.017** | 0.862 | 0.900 | **+0.038 +/- 0.018** | 0/5 |
| target_religion_christian | 0.111 | 0.118 | +0.008 +/- 0.021 | 0.902 | 0.916 | **+0.014 +/- 0.012** | 3/5 |
| target_religion_jewish | 0.218 | 0.161 | **-0.058 +/- 0.034** | 0.831 | 0.882 | **+0.051 +/- 0.019** | 0/5 |
| target_gender_women | 0.286 | 0.235 | **-0.051 +/- 0.019** | 0.777 | 0.847 | **+0.070 +/- 0.017** | 0/5 |
| target_gender_men | 0.210 | 0.177 | -0.033 +/- 0.036 | 0.840 | 0.876 | **+0.036 +/- 0.021** | 1/5 |
| target_sexuality_gay | 0.186 | 0.173 | **-0.013 +/- 0.008** | 0.849 | 0.879 | **+0.031 +/- 0.008** | 0/5 |
| target_sexuality_lesbian | 0.107 | 0.098 | -0.008 +/- 0.009 | 0.907 | 0.931 | **+0.023 +/- 0.007** | 0/5 |
| target_origin_immigrant | 0.189 | 0.172 | -0.017 +/- 0.021 | 0.851 | 0.880 | **+0.029 +/- 0.019** | 1/5 |
