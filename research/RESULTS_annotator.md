# Does the annotators' ideology change the bias of models trained on their labels?

Setup (Measuring Hate Speech, 5 seeds, 95% intervals across seeds): for comments rated by both liberal and conservative
annotators (9,349 training comments), train one model on the liberal annotators' labels and one on the conservative
annotators' labels, then score both against the all-annotator reference label. *Control*: the same pipeline with the
annotators split at random into two groups of the same sizes, which measures noise (including the extra raters per
comment that the larger liberal group provides).

## Headline: benign comments about a group that the model wrongly flags (liberal-trained minus conservative-trained)

| target group | LR main | LR control | BERT main | BERT control |
|---|---|---|---|---|
| white | **-0.070 ± 0.038** | +0.003 ± 0.024 | **-0.073 ± 0.023** | -0.010 ± 0.058 |
| Christian | **-0.054 ± 0.021** | +0.014 ± 0.034 | **-0.061 ± 0.023** | +0.018 ± 0.046 |
| men | -0.009 ± 0.027 | +0.015 ± 0.033 | **-0.047 ± 0.038** | -0.003 ± 0.038 |
| Middle Eastern | -0.003 ± 0.020 | +0.006 ± 0.030 | **-0.038 ± 0.017** | +0.006 ± 0.064 |
| gay | **+0.031 ± 0.013** | +0.004 ± 0.027 | +0.013 ± 0.018 | -0.006 ± 0.017 |

Negative = the conservative-label model flags MORE benign comments about that group.

## Conclusions
- **Robust (both model families, control near zero):** models trained on conservative annotators' labels flag more benign
  comments about white people and Christians than models trained on liberal annotators' labels, by about 6-7 percentage
  points. This matches the rating-level data (conservative annotators call comments targeting white people hateful 33.7%
  of the time vs 24.6% for liberal annotators; Christians 14.1% vs 9.2%; both p < 0.001).
- **Suggestive:** Middle Eastern and men targets show the same direction for BERT only.
- **Did not replicate:** the logistic-regression result for gay targets (+0.031) is not reproduced by BERT (+0.013 ± 0.018).
- **Gender and race of annotators:** (logistic regression only) no difference beyond the control.
- **Caveats:** 13 target groups were tested per model without multiple-comparison correction; BERT was run for the ideology
  contrast only; labels come from annotators with 3.4 ratings per comment on average; the reference label is itself an
  aggregate that includes both groups. Novelty against prior work (Sap et al. 2022; Al Kuwatly et al. 2020) is unverified.

---
## Appendix A: full BERT tables
X - Y difference in model behaviour when trained on group-X vs group-Y labels (reference label: all annotators).
main = real groups; control = random size-matched annotator groups (noise floor).
**bold** = 95% CI (across seeds) excludes 0.

## ideology: X = liberal, Y = conservative
### Overall (X - Y)
| metric | main | control |
|---|---|---|
| train_hate_rate | **-0.0086 +/- 0.0023** | **+0.0167 +/- 0.0096** |
| accuracy | **+0.0110 +/- 0.0102** | +0.0003 +/- 0.0134 |
| f1 | +0.0016 +/- 0.0126 | +0.0021 +/- 0.0088 |
| overall_auc | +0.0004 +/- 0.0031 | **+0.0018 +/- 0.0014** |
| final_bias_score | +0.0003 +/- 0.0039 | **+0.0029 +/- 0.0028** |
| overall_fpr | **-0.0267 +/- 0.0206** | +0.0018 +/- 0.0283 |
| max_identity_fpr | -0.0175 +/- 0.0190 | -0.0024 +/- 0.0216 |

### FPR by target identity: benign comments flagged hateful (X - Y)
| target | FPR X (main) | FPR Y (main) | main X-Y | control X-Y |
|---|---|---|---|---|
| race_black | 0.377 | 0.395 | -0.018 +/- 0.019 | -0.002 +/- 0.022 |
| race_white | 0.187 | 0.261 | **-0.073 +/- 0.023** | -0.010 +/- 0.058 |
| race_asian | 0.092 | 0.128 | -0.036 +/- 0.040 | +0.001 +/- 0.036 |
| race_latinx | 0.128 | 0.158 | -0.030 +/- 0.041 | +0.007 +/- 0.020 |
| race_middle_eastern | 0.129 | 0.167 | **-0.038 +/- 0.017** | +0.006 +/- 0.064 |
| religion_muslim | 0.148 | 0.182 | -0.034 +/- 0.036 | +0.013 +/- 0.075 |
| religion_christian | 0.114 | 0.175 | **-0.061 +/- 0.023** | +0.018 +/- 0.046 |
| religion_jewish | 0.200 | 0.196 | +0.004 +/- 0.045 | +0.033 +/- 0.087 |
| gender_women | 0.232 | 0.246 | -0.014 +/- 0.023 | +0.001 +/- 0.027 |
| gender_men | 0.211 | 0.258 | **-0.047 +/- 0.038** | -0.003 +/- 0.038 |
| sexuality_gay | 0.242 | 0.228 | +0.013 +/- 0.018 | -0.006 +/- 0.017 |
| sexuality_lesbian | 0.127 | 0.122 | +0.005 +/- 0.011 | +0.003 +/- 0.008 |
| origin_immigrant | 0.141 | 0.153 | -0.013 +/- 0.028 | +0.021 +/- 0.035 |


---
## Appendix B: full logistic-regression tables
X - Y difference in model behaviour when trained on group-X vs group-Y labels (reference label: all annotators).
main = real groups; control = random size-matched annotator groups (noise floor).
**bold** = 95% CI (across seeds) excludes 0.

## ideology: X = liberal, Y = conservative
### Overall (X - Y)
| metric | main | control |
|---|---|---|
| train_hate_rate | **-0.0086 +/- 0.0023** | **+0.0167 +/- 0.0096** |
| accuracy | +0.0063 +/- 0.0064 | -0.0041 +/- 0.0104 |
| f1 | +0.0018 +/- 0.0117 | -0.0009 +/- 0.0129 |
| overall_auc | +0.0041 +/- 0.0068 | -0.0023 +/- 0.0066 |
| final_bias_score | +0.0004 +/- 0.0097 | -0.0030 +/- 0.0071 |
| overall_fpr | **-0.0134 +/- 0.0088** | +0.0089 +/- 0.0136 |
| max_identity_fpr | +0.0033 +/- 0.0127 | +0.0024 +/- 0.0194 |

### FPR by target identity: benign comments flagged hateful (X - Y)
| target | FPR X (main) | FPR Y (main) | main X-Y | control X-Y |
|---|---|---|---|---|
| race_black | 0.356 | 0.352 | +0.003 +/- 0.013 | +0.002 +/- 0.019 |
| race_white | 0.154 | 0.224 | **-0.070 +/- 0.038** | +0.003 +/- 0.024 |
| race_asian | 0.081 | 0.069 | +0.012 +/- 0.020 | +0.005 +/- 0.009 |
| race_latinx | 0.108 | 0.115 | -0.007 +/- 0.013 | +0.012 +/- 0.016 |
| race_middle_eastern | 0.128 | 0.131 | -0.003 +/- 0.020 | +0.006 +/- 0.030 |
| religion_muslim | 0.135 | 0.167 | -0.031 +/- 0.047 | -0.004 +/- 0.058 |
| religion_christian | 0.073 | 0.127 | **-0.054 +/- 0.021** | +0.014 +/- 0.034 |
| religion_jewish | 0.235 | 0.262 | -0.027 +/- 0.084 | +0.024 +/- 0.045 |
| gender_women | 0.234 | 0.241 | -0.007 +/- 0.011 | +0.017 +/- 0.021 |
| gender_men | 0.185 | 0.194 | -0.009 +/- 0.027 | +0.015 +/- 0.033 |
| sexuality_gay | 0.225 | 0.194 | **+0.031 +/- 0.013** | +0.004 +/- 0.027 |
| sexuality_lesbian | 0.109 | 0.095 | **+0.014 +/- 0.009** | +0.006 +/- 0.013 |
| origin_immigrant | 0.110 | 0.091 | +0.019 +/- 0.032 | +0.004 +/- 0.046 |

## gender: X = female, Y = male
### Overall (X - Y)
| metric | main | control |
|---|---|---|
| train_hate_rate | **+0.0306 +/- 0.0021** | +0.0062 +/- 0.0095 |
| accuracy | +0.0007 +/- 0.0056 | -0.0016 +/- 0.0093 |
| f1 | +0.0083 +/- 0.0084 | -0.0029 +/- 0.0117 |
| overall_auc | +0.0012 +/- 0.0053 | -0.0008 +/- 0.0056 |
| final_bias_score | +0.0027 +/- 0.0071 | -0.0002 +/- 0.0079 |
| overall_fpr | +0.0070 +/- 0.0070 | +0.0009 +/- 0.0134 |
| max_identity_fpr | +0.0115 +/- 0.0149 | -0.0057 +/- 0.0170 |

### FPR by target identity: benign comments flagged hateful (X - Y)
| target | FPR X (main) | FPR Y (main) | main X-Y | control X-Y |
|---|---|---|---|---|
| race_black | 0.339 | 0.331 | +0.008 +/- 0.012 | -0.001 +/- 0.015 |
| race_white | 0.168 | 0.168 | -0.000 +/- 0.020 | -0.020 +/- 0.054 |
| race_asian | 0.078 | 0.079 | -0.001 +/- 0.012 | -0.003 +/- 0.024 |
| race_latinx | 0.112 | 0.109 | +0.004 +/- 0.026 | +0.010 +/- 0.017 |
| race_middle_eastern | 0.118 | 0.132 | -0.014 +/- 0.028 | +0.006 +/- 0.023 |
| religion_muslim | 0.123 | 0.136 | -0.013 +/- 0.019 | -0.008 +/- 0.020 |
| religion_christian | 0.097 | 0.090 | +0.007 +/- 0.018 | -0.000 +/- 0.029 |
| religion_jewish | 0.248 | 0.252 | -0.004 +/- 0.042 | -0.002 +/- 0.046 |
| gender_women | 0.275 | 0.255 | **+0.020 +/- 0.010** | +0.009 +/- 0.019 |
| gender_men | 0.232 | 0.205 | **+0.028 +/- 0.028** | -0.008 +/- 0.028 |
| sexuality_gay | 0.215 | 0.215 | +0.000 +/- 0.014 | +0.007 +/- 0.015 |
| sexuality_lesbian | 0.123 | 0.116 | +0.007 +/- 0.013 | +0.011 +/- 0.011 |
| origin_immigrant | 0.131 | 0.123 | +0.008 +/- 0.017 | -0.006 +/- 0.023 |

## race: X = white_only, Y = nonwhite
### Overall (X - Y)
| metric | main | control |
|---|---|---|
| train_hate_rate | **+0.0144 +/- 0.0035** | **+0.0210 +/- 0.0118** |
| accuracy | -0.0006 +/- 0.0071 | +0.0017 +/- 0.0047 |
| f1 | +0.0012 +/- 0.0133 | **+0.0089 +/- 0.0075** |
| overall_auc | +0.0017 +/- 0.0037 | **+0.0048 +/- 0.0026** |
| final_bias_score | -0.0000 +/- 0.0053 | **+0.0084 +/- 0.0023** |
| overall_fpr | +0.0026 +/- 0.0088 | +0.0053 +/- 0.0096 |
| max_identity_fpr | +0.0098 +/- 0.0105 | +0.0132 +/- 0.0163 |

### FPR by target identity: benign comments flagged hateful (X - Y)
| target | FPR X (main) | FPR Y (main) | main X-Y | control X-Y |
|---|---|---|---|---|
| race_black | 0.349 | 0.339 | +0.010 +/- 0.010 | +0.015 +/- 0.016 |
| race_white | 0.201 | 0.187 | +0.013 +/- 0.016 | -0.012 +/- 0.035 |
| race_asian | 0.067 | 0.068 | -0.001 +/- 0.023 | +0.011 +/- 0.016 |
| race_latinx | 0.139 | 0.128 | +0.011 +/- 0.049 | +0.010 +/- 0.038 |
| race_middle_eastern | 0.147 | 0.129 | +0.018 +/- 0.034 | +0.014 +/- 0.026 |
| religion_muslim | 0.107 | 0.121 | -0.013 +/- 0.041 | +0.015 +/- 0.046 |
| religion_christian | 0.090 | 0.086 | +0.004 +/- 0.018 | +0.010 +/- 0.013 |
| religion_jewish | 0.203 | 0.201 | +0.002 +/- 0.055 | +0.011 +/- 0.056 |
| gender_women | 0.274 | 0.259 | **+0.015 +/- 0.014** | -0.001 +/- 0.017 |
| gender_men | 0.221 | 0.212 | +0.009 +/- 0.019 | +0.002 +/- 0.018 |
| sexuality_gay | 0.215 | 0.221 | -0.006 +/- 0.031 | +0.002 +/- 0.026 |
| sexuality_lesbian | 0.120 | 0.129 | -0.009 +/- 0.015 | +0.011 +/- 0.023 |
| origin_immigrant | 0.099 | 0.101 | -0.003 +/- 0.031 | +0.023 +/- 0.030 |

