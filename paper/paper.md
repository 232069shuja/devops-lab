# Who Labels Matters: Annotator Ideology and Identity-Term False Positives in Hate-Speech Classifiers

Shuja Ul Rehman (232069), BSSE-F23-A. Draft v0.1. All numbers, tables and figures are generated from the result files by `make_assets.py`.

## Abstract

Hate-speech classifiers are trained on labels produced by people, and those people disagree. We ask whether who produced the labels changes how often a trained classifier wrongly flags benign comments that mention a social group. Using the Measuring Hate Speech corpus ({{n:comments}} comments, {{n:ratings}} ratings, {{n:annotators}} annotators), we first replicate a published comparison of TF-IDF logistic regression with a fine-tuned BERT over {{n:n_seeds}} independent runs: BERT is better on every aggregate metric (accuracy {{n:accuracy_diff}}), but by far less than the original paper reported. We then train models on the labels of liberal annotators and of conservative annotators over the same {{n:ann_n_total}} comments. For both model families, the model trained on conservative labels flags about six to seven percentage points more benign comments about white people and about Christians, while random annotator splits of the same sizes show no such gap. Finally, we test a proposed mitigation, labels that weight liberal and conservative raters equally. With logistic regression (the only model we tested here) it does not remove the dependence on who labels: the balanced model's false-positive rates sit nearer the conservative-label model's than the pooled model's do. Related work has shown that annotator groups label differently and that classifiers trained on group-specific labels differ; our contribution is the ideology split on this corpus, the false-positive view by target group, a size-matched noise control, and the balancing test. All results come from one dataset and five seeds, and we report their limits.

## 1. Introduction

A classifier that flags comments as hateful learns from labelled examples, and a well-documented failure is the false positive on benign comments that merely mention a group: the model learns that the words are a signal of toxicity [@dixon; @borkan]. Khan [@khan] studied this on a Jigsaw dataset by comparing a logistic-regression baseline with a fine-tuned BERT and reported a large accuracy gap between them. We started by replicating that design on a different, openly licensed corpus.

Labels are human judgments, and humans differ. Annotators' beliefs and identities shift toxicity ratings [@sap; @goyal], and on the corpus we use, annotator and target group interact at the label level [@giorgi]. A downstream question follows: if a platform's labels came mostly from one kind of annotator, would its classifier treat some groups differently? We contribute:

- **A replication with uncertainty.** Logistic regression versus BERT, {{n:n_seeds}} runs each with its own split and training seed, with bias metrics and confidence intervals (Section 5.1). An early single-run observation did not survive the repeats; we report that.
- **An ideology-split experiment.** Models trained on liberal versus conservative annotators' labels, scored by false positives per target group, with a size-matched random-split control (Section 5.2).
- **A mitigation test.** Labels that weight the two groups equally, compared with the standard pooled majority vote (Section 5.3).

## 2. Related work

**Annotator identity and labels.** Sap et al. [@sap] found that annotators with more conservative views, and those scoring higher on a racist-beliefs scale, rated anti-Black language as less toxic, and that a widely used toxicity API tracked some groups' ratings more than others'. Goyal et al. [@goyal] recruited three rater pools (African American, LGBTQ, and neither) to label the same comments, found that rater identity significantly affected identity-related ratings, and trained a BERT model per pool, evaluating AUC and per-term BPSN AUC. Al Kuwatly et al. [@kuwatly] trained classifiers on subsets labelled by demographically distinct annotator groups and compared them, reporting that first language, age and education correlate with performance differences (we read only the abstract). Giorgi et al. [@giorgi] analysed annotator-by-target-group bias on the corpus we use, including annotators' ideology, at the label level and with prompted language models; we did not find that they trained classifiers.

**The corpus.** Kennedy et al. [@kennedy] built the Measuring Hate Speech corpus and an item-response-theory score that estimates and removes annotator severity. That correction operates on the label; we study what remains downstream.

**Metrics.** We use the Jigsaw bias metrics (subgroup, BPSN and BNSP AUC) of Borkan et al. [@borkan].

**What is left.** To our knowledge (from a search whose limits are listed in the repository's literature note), we did not find prior work that (i) splits annotators by ideology and trains classifiers on this corpus, (ii) reports false positives by target group for those classifiers, (iii) includes a size-matched random-split control, or (iv) tests a balanced-rater mitigation. We make no claim that such work does not exist.

## 3. Data

We use the public Measuring Hate Speech release (CC BY 4.0) [@kennedy]: {{n:ratings}} annotator ratings of {{n:comments}} comments by {{n:annotators}} annotators, with annotator demographics and indicators of which groups each comment targets. Rows are per rating, so we aggregate to one row per comment before splitting; no comment appears in both training and test data. A comment is labelled hateful when its published hate-speech score exceeds 0.5 ({{n:hate_rate}}% of comments). A comment is treated as targeting a group when at least half of its annotators said so. We report {{n:n_groups}} target groups that have enough comments in every experiment.

For the ideology experiments, annotators who describe themselves as liberal, slightly liberal or extremely liberal form the liberal group ({{n:n_lib}} annotators), and likewise for the conservative group ({{n:n_con}}); neutral and no-opinion annotators are excluded from that contrast.

## 4. Methods

**Models.** (i) TF-IDF over unigrams and bigrams (sublinear term frequency, minimum document frequency 3, at most 100,000 features) with class-balanced logistic regression. (ii) `bert-base-uncased` [@devlin] fine-tuned with a binary cross-entropy loss weighted by the negative-to-positive ratio, maximum length 128, learning rate 2e-5, batch size 32, mixed precision; 3 epochs for the main comparison and 2 for the annotator experiments. Hyperparameters were not tuned.

**Runs.** Each of {{n:n_seeds}} runs draws its own random 80/10/10 split of comments and its own initialisation. Intervals are 95% t-intervals across runs, so they describe run-to-run variation, not sampling uncertainty in the corpus.

**Metrics.** Accuracy, F1 and ROC AUC overall; subgroup, BPSN and BNSP AUC per group, combined by a power mean (p = -5) and into the final bias score of Borkan et al. [@borkan]; and the false-positive rate (FPR) on non-hateful comments about each group at threshold 0.5, which is the quantity in our headline results.

**Annotator-ideology experiment.** We keep the {{n:ann_n_total}} comments rated by at least one liberal and one conservative annotator. For each group we build a label per comment (hateful when at least half of that group's ratings say so). We train one model per group on the same training comments ({{n:ann_n_train}}), and score both on the same held-out comments ({{n:ann_n_test}}) against the dataset's own label. **Control:** we repeat the pipeline after splitting the same annotators at random into two groups of the same sizes as the liberal and conservative groups. Any difference in the control reflects label noise and the unequal number of raters per comment, not ideology.

**Mitigation.** On the same comments we build four training labels: *pooled* (majority over all raters, the standard recipe, dominated by the larger liberal group), *balanced* (hateful when the mean of the liberal and conservative hateful shares is at least 0.5, so each group counts equally), *liberal* and *conservative*. Each model is scored against the liberal raters' label, the conservative raters' label and the dataset label. The *alignment gap* is a metric against the liberal reference minus the same metric against the conservative reference; a model serving both groups equally has a gap near zero.

## 5. Results

### 5.1 Logistic regression versus BERT

BERT is better on every aggregate metric: accuracy {{n:accuracy_lr}} versus {{n:accuracy_bert}}, ROC AUC {{n:overall_auc_lr}} versus {{n:overall_auc_bert}}, and final bias score {{n:final_bias_score_lr}} versus {{n:final_bias_score_bert}} (Table 1). The accuracy gap is about three points, far below the 57.1% versus 89% reported by Khan [@khan] on a different dataset. Figure 1 and Table 2 break the false-positive rate down by target group.

BERT's false-positive rate is clearly lower for several groups and never clearly higher. An early single run had suggested that BERT was worse than logistic regression for white and Christian targets; over {{n:n_seeds}} runs the difference is not distinguishable from zero, so we treat the single-run observation as noise.

![Figure 1. Share of non-hateful comments about each group that each model flags (mean ± 95% interval over runs).](figures/fig1_models.png)

{{include:table_models.md}}

*Table 1. Held-out results, mean ± 95% interval over {{n:n_seeds}} runs. Bold: the interval for the difference excludes zero.*

{{include:table_groups.md}}

*Table 2. False-positive rate and BPSN AUC by target group. Bold: the interval excludes zero.*

### 5.2 Who labels matters

On the raw ratings, conservative annotators call comments targeting white people hateful {{n:race_white_con}}% of the time against {{n:race_white_lib}}% for liberal annotators (p {{n:race_white_p}}), and comments targeting Christians {{n:religion_christian_con}}% against {{n:religion_christian_lib}}% (p {{n:religion_christian_p}}).

The difference reaches the models. For white targets the false-positive rate of the liberal-label model minus the conservative-label model is {{n:ann_white_lr}} for logistic regression and {{n:ann_white_bert}} for BERT, against {{n:ann_white_lr_ctrl}} and {{n:ann_white_bert_ctrl}} in the random-split controls. For Christian targets it is {{n:ann_christian_lr}} and {{n:ann_christian_bert}}, against {{n:ann_christian_lr_ctrl}} and {{n:ann_christian_bert_ctrl}} (Figure 2, Table 3). The conservative-label model flags more benign comments about these groups.

Other groups show smaller or inconsistent differences. A logistic-regression difference for one sexuality group did not replicate with BERT, and middle-eastern and male targets show the same direction for BERT only. We tested every group without a multiple-comparison correction, so single intervals that barely exclude zero should be read with caution; the white and Christian differences are the ones supported by both model families, the controls, and the rating-level evidence above. In logistic-regression runs that split annotators by gender or by race (white-only versus other), differences were small (at most a few points) and inconsistent across groups, and we do not interpret them.

![Figure 2. False-positive rate of the liberal-label model minus the conservative-label model. Black: real groups. Grey: random-split controls.](figures/fig2_annotators.png)

{{include:table_annotators.md}}

*Table 3. As Figure 2. Bold: the interval for the real-group difference excludes zero.*

### 5.3 Does balancing the raters help?

This test uses logistic regression only; the BERT version could not be completed because the free GPU quota we relied on ran out.

Every model, including the conservative-label one, agrees slightly more with the liberal raters' labels (Table 4). This is partly an artefact: the liberal group is about twice the size, so each comment has more liberal ratings and its liberal label is less noisy. Balancing reduces the size of the accuracy gap by only {{n:mit_lr_gapdiff}} (balanced minus pooled).

On false positives, balanced labels move the model toward the conservative-label model rather than removing the dependence. For white targets the false-positive rate is {{n:mit_lr_white_pooled}} when trained on pooled labels, {{n:mit_lr_white_balanced}} on balanced labels, and the single-group models bracket both (Table 5, Figure 3). The balanced recipe also labels more comments hateful than the pooled one, so part of the shift reflects a different effective threshold and not only a different mix of raters; we did not match base rates, which is a limitation of this test. Either way it is a different standard, not a neutral one.

{{include:table_mitigation_gap_lr.md}}

*Table 4. Logistic regression. Agreement with the liberal and the conservative raters' labels, and the alignment gap.*

{{include:table_mitigation_fpr_lr.md}}

*Table 5. Logistic regression. False-positive rate against the dataset label by training label. Bold: the balanced-minus-pooled difference excludes zero.*

<!--bert-->
With BERT ({{n:mit_bert_seeds}} runs, limited by compute), balancing changes the size of the accuracy gap by {{n:mit_bert_gapdiff}} (balanced minus pooled). For white targets the false-positive rate is {{n:mit_bert_white_pooled}} with pooled labels, {{n:mit_bert_white_balanced}} with balanced labels, {{n:mit_bert_white_liberal}} with liberal labels and {{n:mit_bert_white_conservative}} with conservative labels; for Christian targets it is {{n:mit_bert_christian_pooled}}, {{n:mit_bert_christian_balanced}}, {{n:mit_bert_christian_liberal}} and {{n:mit_bert_christian_conservative}} (Tables 6 and 7).

{{include:table_mitigation_gap_bert.md}}

*Table 6. BERT. Agreement with the liberal and the conservative raters' labels, and the alignment gap.*

{{include:table_mitigation_fpr_bert.md}}

*Table 7. BERT. False-positive rate against the dataset label by training label. Bold: the balanced-minus-pooled difference excludes zero.*
<!--/bert-->

![Figure 3. False-positive rate for four target groups by training label.](figures/fig3_mitigation.png)

## 6. Discussion

There is no neutral label to recover. The pooled majority vote quietly encodes the composition of the rater pool: here it behaves much like the liberal-label model, because liberal raters outnumber conservative ones. Giving the two groups equal weight changes the standard but does not remove the dependence on who labels. This does not say which standard is right; it says the choice is a policy choice that dataset builders and platforms make implicitly, and that they should report the composition of their rater pool and, ideally, per-group bias metrics.

**Limitations.** One corpus; ideology is self-reported on a coarse scale; only the liberal-versus-conservative contrast was run with BERT, and the balancing test was run with logistic regression only; the reference label includes both groups' ratings; each comment has about three ratings, so group-level labels are noisy, and the control only partly separates noise from group differences; subgroup test sets are small; five runs give wide t-intervals and say nothing about corpus sampling; BERT was not tuned; we tested many groups without correction; the balanced labels have a higher base rate than the pooled ones, which the test does not control. We did not evaluate other debiasing methods such as reweighting or counterfactual augmentation.

**Ethics.** The corpus contains offensive language and the labels reflect the views of the people who gave them. Our classifiers are research prototypes and should not be used for automated moderation without human review. We found that conservative annotators and liberal annotators disagree about some targets; we make no claim that either group's labels are correct.

## 7. Conclusion

A fine-tuned BERT improves on logistic regression modestly and consistently on this corpus. More importantly, which annotators produced the labels changes how often a trained model flags benign comments about white people and about Christians, by about six to seven points for both model families, beyond what random annotator splits produce. In logistic regression, weighting the two annotator groups equally does not remove this dependence; whether BERT behaves the same is untested. The balancing test with BERT, replication on other corpora and with other attributes, a fuller literature review, and tests of other mitigations are the natural next steps.

## Data and code availability

Code, results, the trained logistic-regression model and a demo are at https://github.com/232069shuja/devops-lab. The corpus is available from the Hugging Face hub as ucberkeley-dlab/measuring-hate-speech.

## References

- [@kuwatly] H. Al Kuwatly, M. Wich, and G. Groh, "Identifying and measuring annotator bias based on annotators' demographic characteristics," in *Proc. Fourth Workshop on Online Abuse and Harms*, 2020, pp. 184-190.
- [@borkan] D. Borkan, L. Dixon, J. Sorensen, N. Thain, and L. Vasserman, "Nuanced metrics for measuring unintended bias with real data for text classification," in *Companion Proc. World Wide Web Conf. (WWW)*, 2019, arXiv:1903.04561.
- [@devlin] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in *Proc. NAACL-HLT*, 2019, arXiv:1810.04805.
- [@dixon] L. Dixon, J. Li, J. Sorensen, N. Thain, and L. Vasserman, "Measuring and mitigating unintended bias in text classification," in *Proc. AAAI/ACM Conf. AI, Ethics, and Society (AIES)*, 2018, pp. 67-73.
- [@giorgi] T. Giorgi, L. Cima, T. Fagni, M. Avvenuti, and S. Cresci, "Human and LLM biases in hate speech annotations: A socio-demographic analysis of annotators and targets," in *Proc. Int. AAAI Conf. Web and Social Media (ICWSM)*, 2025, arXiv:2410.07991.
- [@goyal] N. Goyal, I. Kivlichan, R. Rosen, and L. Vasserman, "Is your toxicity my toxicity? Exploring the impact of rater identity on toxicity annotation," *Proc. ACM Hum.-Comput. Interact.*, vol. 6, no. CSCW2, Art. 363, 2022, arXiv:2205.00501.
- [@kennedy] C. J. Kennedy, G. Bacon, A. Sahn, and C. von Vacano, "Constructing interval variables via faceted Rasch measurement and multitask deep learning: a hate speech application," 2020, arXiv:2009.10277.
- [@khan] M. A. Khan, "Determination of toxic comments and unintended model bias minimization using deep learning approach," 2023, arXiv:2311.04789.
- [@sap] M. Sap, S. Swayamdipta, L. Vianna, X. Zhou, Y. Choi, and N. A. Smith, "Annotators with attitudes: How annotator beliefs and identities bias toxic language detection," in *Proc. NAACL*, 2022, pp. 5884-5906.
