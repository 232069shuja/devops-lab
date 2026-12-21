# Who Labels Matters: Annotator Ideology and Identity-Term False Positives in Hate-Speech Classifiers

Shuja Ul Rehman (232069), BSSE-F23-A.

## Abstract

**Problem.** Hate-speech classifiers learn from labels produced by people, and those people disagree; a model can inherit the views of whoever labelled its data and wrongly flag benign comments that mention a social group. **Previous solutions.** Earlier work debiases models after labelling, models each annotator separately, or trains one classifier per identity pool. We did not find a test of annotator ideology with a noise control. **Our solution.** On the Measuring Hate Speech corpus (39,565 comments, 135,556 ratings) we train TF-IDF logistic regression and BERT on labels from liberal and from conservative annotators, compare both with size-matched random splits, test labels that weight the two groups equally, and release the study as a containerised, continuously tested platform. **Most important results.** (1) BERT beats logistic regression on every aggregate metric over 5 runs (accuracy 0.812 ± 0.012 versus 0.781 ± 0.007), a much smaller gap than the base paper reported. (2) Models trained on conservative annotators' labels flag about six to seven percentage points more benign comments about white people and about Christians, for both model families. (3) Random annotator splits show no such gap. (4) With logistic regression, balancing the two groups does not remove the dependence on who labels. (5) An automated end-to-end gate rebuilds and tests the whole platform before any deployment. All results come from one corpus and five runs.

## 1. Introduction

Online platforms receive far more comments than people can read, so they rely on classifiers to decide which comments are hidden, ranked lower or sent to a moderator. These systems are only as good as the examples they learn from. A typical pipeline collects comments, asks several annotators whether each one is hateful, takes a majority vote, and treats the result as the truth. The vote hides an important fact: people disagree about what is hateful, and they do not disagree at random.

**The research problem.** A well-documented failure of hate-speech classifiers is the false positive on a benign comment that merely mentions a social group. Because identity terms occur often in hateful training examples, a model can learn that the words themselves are a signal of toxicity [1], [2]. A sentence such as "I am a Muslim woman" may then score higher than the same sentence about another group. The harm falls on the people the system is meant to protect, since their ordinary speech is the speech that gets removed. Most studies trace this failure to the text: which words appear, and how often. We look at a second source, the annotators. If a platform's labels came mostly from one kind of annotator, would its classifier treat some groups differently?

**The research gap.** Three lines of evidence make the question worth asking. First, annotators' beliefs and identities shift their toxicity ratings [3], [4]. Second, on the corpus we use, annotator and target group interact at the level of individual labels [5]. Third, classifiers trained on the labels of different identity pools behave differently [4], [6]. What we did not find is a study that connects the three for political ideology: one that trains classifiers on the labels of liberal and of conservative annotators, measures false positives for each target group, and checks whether the difference is larger than the difference between two random groups of the same size. The last step matters. Any two groups of annotators will produce somewhat different labels, and a smaller group produces noisier ones. Without a control, noise can be mistaken for ideology. It is also unclear whether the obvious remedy, giving both groups equal weight, solves the problem.

**Motivation.** The question has practical weight. Dataset builders rarely report the political composition of their annotators, although they choose it, knowingly or not, when they choose where to recruit. If that choice changes which benign comments are flagged, it is a policy decision and should be visible as one. The work also has a methodological motive. Our base paper, Khan [7], compared logistic regression with a fine-tuned BERT on a Jigsaw dataset and reported accuracy of 57.1% against 89%. A result of that size deserves a replication on other data, with repeated runs and intervals. Finally, claims about bias are hard to trust when the code cannot be run again. We therefore treat reproducibility as part of the research, and deliver the study as a system that anyone can build, test and query.

**Framework.** Figure 1 shows the complete framework. Ratings from the public corpus are aggregated in three ways: over all annotators, by annotator ideology, and by random groups of matched size. Two model families are trained on the resulting labels and evaluated with bias metrics for every target group. The exported model then moves into a deployable platform, where a PHP interface, a Python model service and a web front end let a reader test the findings, and where automated pipelines check that every implementation still gives the same scores.

![Figure 1. The complete research framework, from annotator ratings to a tested and deployed platform.](figures/fig_framework.png)

**Contributions.** This paper makes four contributions:

- **A replication with uncertainty.** We compare logistic regression with BERT over 5 runs, each with its own split and training seed, and report bias metrics with confidence intervals (Section 5.1). BERT is better on every aggregate metric, but the accuracy gap is about three points. An early single-run observation did not survive the repeats, and we report that too.
- **An ideology-split experiment with a noise control.** We train models on liberal and on conservative annotators' labels for the same comments, score false positives per target group, and repeat the procedure with size-matched random splits (Section 5.2). The gap for white and Christian targets appears in both model families and not in the controls.
- **A test of an intuitive remedy.** We compare labels that weight the two groups equally with the standard pooled majority vote (Section 5.3). Balancing changes the standard the model applies; it does not remove the dependence on who labels.
- **A reproducible research platform.** We package the model, the interfaces and the infrastructure as code, with independent pipelines for each component and an end-to-end gate that blocks deployment when any check fails (Section 6).

The rest of the paper is organised as follows. Section 2 reviews related work. Section 3 describes the data and Section 4 the methods. Section 5 reports the results. Section 6 presents the system architecture and the DevOps pipeline. Section 7 discusses the findings, Section 8 sets out limitations and future work, and Section 9 concludes.

## 2. Related Work

We group earlier studies by the question they answer: how hate speech is defined and detected, how unintended bias is measured and reduced, how annotators shape labels, and how models can learn from disagreement. Table 1 compares the studies closest to ours.

**Hate-speech detection and its training data.** Davidson et al. [8] showed why the task is hard. They collected tweets with a crowd-sourced hate-speech lexicon, had crowd workers separate hate speech, merely offensive language and neither, and found that lexical methods have low precision because they treat every message containing a listed term as hateful. Founta et al. [9] studied the labels themselves in an eight-month project on abusive behaviour on Twitter, using crowdsourcing at scale and statistical analysis to merge or eliminate overlapping label categories. Sap et al. [10] moved beyond a yes-or-no label with Social Bias Frames, which describe the implied meaning and the power relations behind a statement. Vidgen and Derczynski [11] reviewed how abusive-language datasets are created and gave evidence-based recommendations for building them; the subtitle of their paper, "garbage in, garbage out", states the concern that motivates our work. These studies improve what is labelled and how. They do not ask how the outcome would change if a different group of people had done the labelling. For modelling, the field moved from sparse features to pre-trained transformers such as BERT [12]. Khan [7], our base paper, compared the two approaches directly and combined BERT with a weighted loss to handle class imbalance. We repeat that comparison on an openly licensed corpus and add repeated runs, because one run cannot separate a real difference from a lucky split.

**Unintended bias in classifiers.** Dixon et al. [1] showed that classifiers can learn to associate identity terms with toxicity because of how those terms are distributed in training data, and proposed balancing the data as mitigation. Borkan et al. [2] introduced threshold-agnostic metrics, including subgroup, BPSN and BNSP AUC, that show how score distributions differ between groups; we use these metrics unchanged. Park et al. [13] measured gender bias in abusive-language models and reported reductions of 90 to 98% from debiased embeddings, gender-swapped data and fine-tuning on a larger corpus. Davidson et al. [14] trained classifiers on five Twitter datasets and found that all of them predicted abuse at substantially higher rates for tweets written in African-American English. Their result points at the datasets, and not at one model, as the source of the problem. Röttger et al. [15] argued that held-out accuracy hides specific weaknesses and built HateCheck, a suite of functional tests covering 29 model functionalities. Zhou et al. [16] tested recent debiasing methods for toxic-language detection, found them limited, and concluded that debiasing a model trained on biased data is less effective than relabelling the data. That conclusion leads directly to our question: if labels are the place to intervene, whose labels should be used?

**Who the annotators are.** Several studies show that the answer matters. Al Kuwatly et al. [6] trained classifiers on subsets labelled by demographically distinct annotator groups and reported that first language, age and education correlate with performance differences. Kumar et al. [17] surveyed 17,280 participants and found that groups historically at risk of harassment, such as LGBTQ+ people and young adults, were more likely to flag a random comment as toxic; they also showed that personalised tuning improves on a single classifier for everyone. Sap et al. [3] linked ratings to beliefs. More conservative annotators, and those scoring higher on a scale of racist beliefs, rated anti-Black language as less toxic. Goyal et al. [4] built three rater pools (African American, LGBTQ, and neither), had each label the same comments, and trained a BERT model per pool; rater identity was a significant factor in identity-related ratings. This is the closest study to ours in design. Giorgi et al. [5] analysed the same corpus that we use and described widespread biases that depend on both the annotator's and the target's attributes, then compared them with the biases of persona-based language models. Their analysis stays at the level of labels. We take the next step and measure what happens to classifiers trained on those labels.

**Learning from disagreement.** A parallel line of work questions the majority vote itself. Prabhakaran et al. [18] showed empirically that aggregating labels can under-represent individual and group perspectives, and recommended releasing annotator-level labels; our experiments are possible only because the corpus does this. Röttger et al. [19] distinguished a descriptive paradigm, which invites subjectivity, from a prescriptive one, which enforces a single standard, and argued that dataset creators should state which they want. Davani et al. [20] predicted each annotator's judgement as a separate subtask over a shared representation, and matched or exceeded models trained on aggregated labels. Gordon et al. [21] proposed jury learning, in which the practitioner states which people, and in what proportion, should determine a prediction. Fleisig et al. [22] modelled the opinions of the group a text targets, since that group may be a small part of the annotator pool, and Deng et al. [23] learned representations of annotators and of their annotations. Kennedy et al. [24], who built our corpus, took a measurement approach: an item-response-theory model estimates each annotator's severity and removes it from a continuous hate-speech score. These methods are more expressive than ours. They also need annotator-level labels and a more complex model. Many deployed systems still train an ordinary classifier on one aggregated label, and that is the case we examine.

**What these lines of work leave open.** Read together, the studies above point in one direction. Work on training data and unintended bias locates the problem in the dataset; work on annotators shows that a dataset carries the views of the people who labelled it; and work on disagreement shows that a majority vote hides those views. Each line stops short of the next. Studies of bias rarely record who the annotators were. Studies of annotators often end at the ratings, so the size of the effect on a trained model remains unknown. Studies that model disagreement usually judge success by how well individual ratings are predicted, not by which benign comments are wrongly flagged. Where group-specific classifiers have been trained, we did not find a comparison with random groups of the same size, which is needed to tell a real group effect from the noise that any split produces. Our design joins these pieces while keeping the models deliberately ordinary, so that any difference can be attributed to the labels.

| Study | Data and annotators | Approach | Classifier per annotator group | Difference from this work |
|---|---|---|---|---|
| Dixon et al. [1] | Online comments; annotators not studied | Balances training data by identity term | No | Treats the text, not the labeller, as the source of bias |
| Davidson et al. [14] | Five Twitter datasets | Compares predictions by dialect | No | Bias by author dialect, not by annotator group |
| Al Kuwatly et al. [6] | Demographically distinct annotator groups | Trains and compares classifiers per group | Yes | Reports first language, age and education, not ideology |
| Sap et al. [3] | Politically diverse participants | Relates beliefs to ratings | No | Shows the effect in ratings, not in trained models per group |
| Goyal et al. [4] | Three identity pools, same comments | One BERT model per pool | Yes | Identity, not ideology; we found no random-split control |
| Davani et al. [20] | Annotator-level labels | Multi-task model of each annotator | No | Changes the model; we change only the labels |
| Giorgi et al. [5] | Same corpus as ours | Annotator-by-target analysis; persona-based models | No | Stops at labels; trains no classifier that we found |
| Khan [7] (base paper) | Jigsaw comments | Logistic regression against BERT | No | Different corpus; annotators not considered |
| This work | 7,912 annotators, 39,565 comments | Ideology split, random-split control, balanced labels | Yes | Combines all three on one corpus with two model families |

*Table 1. Comparison with the most closely related studies.*

**How our work differs.** To our knowledge, from a search whose limits are recorded in the project repository, no earlier study (i) splits annotators by ideology and trains classifiers on this corpus, (ii) reports the false positives of those classifiers for each target group, (iii) includes a random-split control of matched size, or (iv) tests a balanced-rater remedy against the pooled vote. We do not claim that such work does not exist, or that annotator effects are a new finding. Our contribution is to follow one specific effect, ideology, from the rating to the trained model, while separating it from noise. A further difference lies in delivery. We found no description in these papers of a service that is rebuilt and tested end to end on every change; we provide one, so that a reader can check the published model and not only read about it.

## 3. Data

We use the public Measuring Hate Speech release (CC BY 4.0) [24]: 135,556 annotator ratings of 39,565 comments by 7,912 annotators, with annotator demographics and indicators of which groups each comment targets. Rows are per rating, so we aggregate to one row per comment before splitting; no comment appears in both training and test data. A comment is labelled hateful when its published hate-speech score exceeds 0.5 (26.2% of comments). A comment is treated as targeting a group when at least half of its annotators said so. We report 13 target groups that have enough comments in every experiment.

For the ideology experiments, annotators who describe themselves as liberal, slightly liberal or extremely liberal form the liberal group (4,275 annotators), and likewise for the conservative group (2,019); neutral and no-opinion annotators are excluded from that contrast.

## 4. Methods

**Models.** (i) TF-IDF over unigrams and bigrams (sublinear term frequency, minimum document frequency 3, at most 100,000 features) with class-balanced logistic regression. (ii) `bert-base-uncased` [12] fine-tuned with a binary cross-entropy loss weighted by the negative-to-positive ratio, maximum length 128, learning rate 2e-5, batch size 32, mixed precision; 3 epochs for the main comparison and 2 for the annotator experiments. Hyperparameters were not tuned.

**Runs.** Each of 5 runs draws its own random 80/10/10 split of comments and its own initialisation. Intervals are 95% t-intervals across runs, so they describe run-to-run variation, not sampling uncertainty in the corpus.

**Metrics.** Accuracy, F1 and ROC AUC overall; subgroup, BPSN and BNSP AUC per group, combined by a power mean (p = -5) and into the final bias score of Borkan et al. [2]; and the false-positive rate (FPR) on non-hateful comments about each group at threshold 0.5, which is the quantity in our headline results.

**Annotator-ideology experiment.** We keep the 13,355 comments rated by at least one liberal and one conservative annotator. For each group we build a label per comment (hateful when at least half of that group's ratings say so). We train one model per group on the same training comments (9,349), and score both on the same held-out comments (4,006) against the dataset's own label. **Control:** we repeat the pipeline after splitting the same annotators at random into two groups of the same sizes as the liberal and conservative groups. Any difference in the control reflects label noise and the unequal number of raters per comment, not ideology.

**Mitigation.** On the same comments we build four training labels: *pooled* (majority over all raters, the standard recipe, dominated by the larger liberal group), *balanced* (hateful when the mean of the liberal and conservative hateful shares is at least 0.5, so each group counts equally), *liberal* and *conservative*. Each model is scored against the liberal raters' label, the conservative raters' label and the dataset label. The *alignment gap* is a metric against the liberal reference minus the same metric against the conservative reference; a model serving both groups equally has a gap near zero.

## 5. Results

### 5.1 Logistic regression versus BERT

BERT is better on every aggregate metric: accuracy 0.781 ± 0.007 versus 0.812 ± 0.012, ROC AUC 0.846 ± 0.009 versus 0.883 ± 0.008, and final bias score 0.838 ± 0.007 versus 0.881 ± 0.007 (Table 2). The accuracy gap is about three points, far below the 57.1% versus 89% reported by Khan [7] on a different dataset. Figure 2 and Table 3 break the false-positive rate down by target group.

BERT's false-positive rate is clearly lower for several groups and never clearly higher. An early single run had suggested that BERT was worse than logistic regression for white and Christian targets; over 5 runs the difference is not distinguishable from zero, so we treat the single-run observation as noise.

![Figure 2. Share of non-hateful comments about each group that each model flags (mean ± 95% interval over runs).](figures/fig1_models.png)

| Metric | Logistic regression | BERT | BERT minus LR |
|---|---|---|---|
| Accuracy | 0.781 ± 0.007 | 0.812 ± 0.012 | **+0.031 ± 0.011** |
| F1 | 0.636 ± 0.008 | 0.684 ± 0.012 | **+0.048 ± 0.013** |
| ROC AUC | 0.846 ± 0.009 | 0.883 ± 0.008 | **+0.037 ± 0.011** |
| Subgroup AUC (power mean) | 0.835 ± 0.005 | 0.880 ± 0.011 | **+0.045 ± 0.013** |
| BPSN AUC (power mean) | 0.857 ± 0.009 | 0.892 ± 0.009 | **+0.035 ± 0.012** |
| BNSP AUC (power mean) | 0.814 ± 0.011 | 0.867 ± 0.009 | **+0.053 ± 0.013** |
| Final bias score | 0.838 ± 0.007 | 0.881 ± 0.007 | **+0.042 ± 0.011** |
| False-positive rate | 0.198 ± 0.006 | 0.171 ± 0.014 | **-0.027 ± 0.016** |
| Highest group false-positive rate | 0.293 ± 0.029 | 0.235 ± 0.025 | **-0.058 ± 0.030** |

*Table 2. Held-out results, mean ± 95% interval over 5 runs. Bold: the interval for the difference excludes zero.*

| Target group | FPR, LR | FPR, BERT | FPR: BERT minus LR | BPSN AUC: BERT minus LR | Runs where BERT flags more |
|---|---|---|---|---|---|
| race black | 0.189 ± 0.011 | 0.171 ± 0.007 | **-0.018 ± 0.018** | **+0.030 ± 0.015** | 0 / 5 |
| race white | 0.145 ± 0.020 | 0.152 ± 0.028 | +0.007 ± 0.026 | +0.012 ± 0.014 | 2 / 5 |
| race asian | 0.101 ± 0.021 | 0.094 ± 0.012 | -0.007 ± 0.029 | **+0.019 ± 0.012** | 2 / 5 |
| race latinx | 0.137 ± 0.043 | 0.118 ± 0.038 | -0.019 ± 0.048 | **+0.033 ± 0.023** | 2 / 5 |
| race middle eastern | 0.161 ± 0.030 | 0.143 ± 0.024 | **-0.018 ± 0.018** | **+0.030 ± 0.016** | 0 / 5 |
| religion muslim | 0.184 ± 0.012 | 0.139 ± 0.013 | **-0.045 ± 0.017** | **+0.038 ± 0.018** | 0 / 5 |
| religion christian | 0.111 ± 0.039 | 0.118 ± 0.033 | +0.008 ± 0.021 | **+0.014 ± 0.012** | 3 / 5 |
| religion jewish | 0.218 ± 0.083 | 0.161 ± 0.071 | **-0.058 ± 0.034** | **+0.051 ± 0.019** | 0 / 5 |
| gender women | 0.286 ± 0.021 | 0.235 ± 0.025 | **-0.051 ± 0.019** | **+0.070 ± 0.017** | 0 / 5 |
| gender men | 0.210 ± 0.031 | 0.177 ± 0.029 | -0.033 ± 0.036 | **+0.036 ± 0.021** | 1 / 5 |
| sexuality gay | 0.186 ± 0.031 | 0.173 ± 0.035 | **-0.013 ± 0.008** | **+0.031 ± 0.008** | 0 / 5 |
| sexuality lesbian | 0.107 ± 0.018 | 0.098 ± 0.019 | -0.008 ± 0.009 | **+0.023 ± 0.007** | 0 / 5 |
| origin immigrant | 0.189 ± 0.024 | 0.172 ± 0.042 | -0.017 ± 0.021 | **+0.029 ± 0.019** | 1 / 5 |

*Table 3. False-positive rate and BPSN AUC by target group. Bold: the interval excludes zero.*

### 5.2 Who labels matters

On the raw ratings, conservative annotators call comments targeting white people hateful 33.7% of the time against 24.6% for liberal annotators (p < 0.001), and comments targeting Christians 14.1% against 9.2% (p < 0.001).

The difference reaches the models. For white targets the false-positive rate of the liberal-label model minus the conservative-label model is -0.070 ± 0.038 for logistic regression and -0.073 ± 0.023 for BERT, against +0.003 ± 0.024 and -0.010 ± 0.058 in the random-split controls. For Christian targets it is -0.054 ± 0.021 and -0.061 ± 0.023, against +0.014 ± 0.034 and +0.018 ± 0.046 (Figure 3, Table 4). The conservative-label model flags more benign comments about these groups.

Other groups show smaller or inconsistent differences. A logistic-regression difference for one sexuality group did not replicate with BERT, and middle-eastern and male targets show the same direction for BERT only. We tested every group without a multiple-comparison correction, so single intervals that barely exclude zero should be read with caution; the white and Christian differences are the ones supported by both model families, the controls, and the rating-level evidence above. In logistic-regression runs that split annotators by gender or by race (white-only versus other), differences were small (at most a few points) and inconsistent across groups, and we do not interpret them.

![Figure 3. False-positive rate of the liberal-label model minus the conservative-label model. Black: real groups. Grey: random-split controls.](figures/fig2_annotators.png)

| Target group | LR: liberal minus conservative | LR: random-split control | BERT: liberal minus conservative | BERT: random-split control |
|---|---|---|---|---|
| race white | **-0.070 ± 0.038** | +0.003 ± 0.024 | **-0.073 ± 0.023** | -0.010 ± 0.058 |
| religion christian | **-0.054 ± 0.021** | +0.014 ± 0.034 | **-0.061 ± 0.023** | +0.018 ± 0.046 |
| gender men | -0.009 ± 0.027 | +0.015 ± 0.033 | **-0.047 ± 0.038** | -0.003 ± 0.038 |
| race middle eastern | -0.003 ± 0.020 | +0.006 ± 0.030 | **-0.038 ± 0.017** | +0.006 ± 0.064 |
| race asian | +0.012 ± 0.020 | +0.005 ± 0.009 | -0.036 ± 0.040 | +0.001 ± 0.036 |
| religion muslim | -0.031 ± 0.047 | -0.004 ± 0.058 | -0.034 ± 0.036 | +0.013 ± 0.075 |
| race latinx | -0.007 ± 0.013 | +0.012 ± 0.016 | -0.030 ± 0.041 | +0.007 ± 0.020 |
| race black | +0.003 ± 0.013 | +0.002 ± 0.019 | -0.018 ± 0.019 | -0.002 ± 0.022 |
| gender women | -0.007 ± 0.011 | +0.017 ± 0.021 | -0.014 ± 0.023 | +0.001 ± 0.027 |
| origin immigrant | +0.019 ± 0.032 | +0.004 ± 0.046 | -0.013 ± 0.028 | +0.021 ± 0.035 |
| religion jewish | -0.027 ± 0.084 | +0.024 ± 0.045 | +0.004 ± 0.045 | +0.033 ± 0.087 |
| sexuality lesbian | **+0.014 ± 0.009** | +0.006 ± 0.013 | +0.005 ± 0.011 | +0.003 ± 0.008 |
| sexuality gay | **+0.031 ± 0.013** | +0.004 ± 0.027 | +0.013 ± 0.018 | -0.006 ± 0.017 |

*Table 4. As Figure 3. Bold: the interval for the real-group difference excludes zero.*

### 5.3 Does balancing the raters help?

This test uses logistic regression only; the BERT version could not be completed because the free GPU quota we relied on ran out.

Every model, including the conservative-label one, agrees slightly more with the liberal raters' labels (Table 5). This is partly an artefact: the liberal group is about twice the size, so each comment has more liberal ratings and its liberal label is less noisy. Balancing reduces the size of the accuracy gap by only -0.004 ± 0.003 (balanced minus pooled).

On false positives, balanced labels move the model toward the conservative-label model rather than removing the dependence. For white targets the false-positive rate is 0.174 ± 0.015 when trained on pooled labels, 0.213 ± 0.012 on balanced labels, and the single-group models bracket both (Table 6, Figure 4). The balanced recipe also labels more comments hateful than the pooled one, so part of the shift reflects a different effective threshold and not only a different mix of raters; we did not match base rates, which is a limitation of this test. Either way it is a different standard, not a neutral one.

| Trained on | Accuracy vs liberal raters | Accuracy vs conservative raters | Accuracy gap | F1 gap |
|---|---|---|---|---|
| pooled | 0.785 ± 0.003 | 0.773 ± 0.006 | +0.013 ± 0.006 | +0.014 ± 0.011 |
| balanced | 0.776 ± 0.002 | 0.767 ± 0.005 | +0.009 ± 0.007 | +0.007 ± 0.013 |
| liberal | 0.787 ± 0.007 | 0.772 ± 0.006 | +0.015 ± 0.007 | +0.017 ± 0.014 |
| conservative | 0.773 ± 0.002 | 0.764 ± 0.003 | +0.009 ± 0.003 | +0.007 ± 0.004 |

*Table 5. Logistic regression. Agreement with the liberal and the conservative raters' labels, and the alignment gap.*

| Target group | pooled | balanced | liberal | conservative | balanced minus pooled |
|---|---|---|---|---|---|
| race black | 0.355 ± 0.018 | 0.362 ± 0.019 | 0.356 ± 0.018 | 0.352 ± 0.022 | **+0.007 ± 0.006** |
| race white | 0.174 ± 0.015 | 0.213 ± 0.012 | 0.154 ± 0.023 | 0.224 ± 0.027 | **+0.039 ± 0.021** |
| race asian | 0.083 ± 0.028 | 0.094 ± 0.026 | 0.081 ± 0.019 | 0.069 ± 0.028 | **+0.011 ± 0.005** |
| race latinx | 0.119 ± 0.017 | 0.141 ± 0.003 | 0.108 ± 0.029 | 0.115 ± 0.025 | **+0.022 ± 0.021** |
| race middle eastern | 0.115 ± 0.015 | 0.142 ± 0.020 | 0.128 ± 0.023 | 0.131 ± 0.025 | **+0.027 ± 0.022** |
| religion muslim | 0.121 ± 0.018 | 0.162 ± 0.016 | 0.135 ± 0.027 | 0.167 ± 0.027 | **+0.041 ± 0.009** |
| religion christian | 0.083 ± 0.023 | 0.109 ± 0.017 | 0.073 ± 0.020 | 0.127 ± 0.007 | **+0.025 ± 0.018** |
| religion jewish | 0.235 ± 0.057 | 0.266 ± 0.020 | 0.235 ± 0.050 | 0.262 ± 0.044 | +0.032 ± 0.047 |
| gender women | 0.241 ± 0.019 | 0.259 ± 0.015 | 0.234 ± 0.015 | 0.241 ± 0.017 | **+0.018 ± 0.007** |
| gender men | 0.183 ± 0.011 | 0.208 ± 0.007 | 0.185 ± 0.010 | 0.194 ± 0.025 | **+0.025 ± 0.005** |
| sexuality gay | 0.217 ± 0.023 | 0.225 ± 0.023 | 0.225 ± 0.021 | 0.194 ± 0.020 | +0.008 ± 0.015 |
| sexuality lesbian | 0.102 ± 0.017 | 0.105 ± 0.013 | 0.109 ± 0.014 | 0.095 ± 0.017 | +0.003 ± 0.006 |
| origin immigrant | 0.095 ± 0.024 | 0.135 ± 0.029 | 0.110 ± 0.033 | 0.091 ± 0.020 | **+0.040 ± 0.026** |

*Table 6. Logistic regression. False-positive rate against the dataset label by training label. Bold: the balanced-minus-pooled difference excludes zero.*



![Figure 4. False-positive rate for four target groups by training label.](figures/fig3_mitigation.png)

## 6. System Architecture, DevOps Pipeline and Reproducibility

A finding about bias is useful only if others can rebuild it. We therefore maintain the study as one version-controlled system. Figure 5 shows its architecture and pipeline.

**Architecture.** The front end is an Angular application served by Nginx. It sends every request to a PHP 8.3 interface at the same address, so ordinary use needs no cross-origin access; other origins must be on an explicit list. The PHP tier validates input, manages accounts and sessions, stores readings in MariaDB, and calls a Python service that hosts the research model. If that service stops, logistic regression falls back to a PHP implementation, and every response names the component that produced the score. The logistic-regression model is exported once as a JSON file. The Python, PHP and TypeScript implementations are each tested against the same reference probabilities from scikit-learn, with a tolerance of 0.0001.

**Containers.** Docker Compose builds and starts four services on a private bridge network with one command. Only the web port is public; the model service and the database publish no ports. Images carry a semantic version tag, secrets come from an environment file that is never committed, and health checks control the start order.

**Decoupled and combined pipelines.** GitHub Actions runs separate workflows for the PHP interface (syntax check, static analysis, unit tests), the front end (lint, type check, unit tests, production build) and the model service. Path filters start each one only when its own files or the shared model change, so a failure in one component is not reported against another. A combined workflow then builds every container, runs browser and interface tests through the full stack, and stops the model service to confirm the fallback. Deployment jobs depend on this workflow and do not run if an assertion fails.

![Figure 5. System architecture and delivery pipeline.](figures/fig_architecture.png)

**Cloud deployment and configuration.** The platform runs on one Amazon EC2 instance (t3.small, two virtual CPUs, 2 GB of memory) with Ubuntu 24.04. Its security group admits web traffic on port 80, and SSH only from the administrator's address. An Ansible playbook installs and verifies three diagnostic tools in all four containers and probes each web service. A second run reports no changes, which shows that the playbook is idempotent. Table 7 lists the measurements we recorded.

| Measurement | Value |
|---|---|
| PHP workflow | 13 s |
| Front-end workflow | 25 s |
| Model-service workflow | 7 s |
| Combined end-to-end workflow | 84 s, of which 53 s build and start the containers |
| Clean build and start on EC2 | 95 s |
| Memory used by the four containers on EC2 | 284 MiB |
| Median prediction time on EC2 (200 requests, measured on the server) | 3.3 ms |
| 95th percentile prediction time on EC2 | 3.6 ms |
| Containers changed by the second Ansible run | 0 of 4 |

*Table 7. Pipeline and deployment measurements, one observation each unless stated.*

**Reproducing the study.** The repository contains the training and analysis code, a documented 2,000-comment sample of the corpus with a data dictionary, the exported model, the infrastructure code and this manuscript. The full corpus is downloaded from its publisher.

## 7. Discussion

There is no neutral label to recover. The pooled majority vote quietly encodes the composition of the rater pool: here it behaves much like the liberal-label model, because liberal raters outnumber conservative ones. Giving the two groups equal weight changes the standard but does not remove the dependence on who labels. This does not say which standard is right; it says the choice is a policy choice that dataset builders and platforms make implicitly, and that they should report the composition of their rater pool and, ideally, per-group bias metrics.

## 8. Limitations and Future Work

**Data.** The study uses one corpus. Ideology is self-reported on a coarse scale. Each comment has about three ratings, so group-level labels are noisy, and the control separates noise from group differences only partly. The reference label includes both groups' ratings, and test sets for single target groups are small.

**Experiments.** The balancing test was run with logistic regression only. BERT was not tuned. Five runs give wide t-intervals and say nothing about corpus sampling. We tested many groups without correcting for multiple comparisons. The balanced labels have a higher base rate than the pooled ones, which the test does not control. We did not evaluate other debiasing methods, such as reweighting or counterfactual augmentation.

**System.** The public instance serves logistic regression over plain HTTP on a single server. The BERT weights are not deployed, and the measurements in Table 7 describe one small machine, not behaviour under load.

**Future work.** The next steps follow from these limits: run the balancing test with BERT and with matched base rates; repeat the ideology split on other corpora and with other annotator attributes; correct for multiple comparisons in a pre-specified analysis; compare balanced labels with methods that model annotators directly [20], [21], [22]; and extend the platform with HTTPS, a deployed BERT service and load tests.

**Ethics.** The corpus contains offensive language and the labels reflect the views of the people who gave them. Our classifiers are research prototypes and should not be used for automated moderation without human review. We found that conservative and liberal annotators disagree about some targets; we make no claim that either group's labels are correct.

## 9. Conclusion

A fine-tuned BERT improves on logistic regression modestly and consistently on this corpus. More importantly, which annotators produced the labels changes how often a trained model flags benign comments about white people and about Christians, by about six to seven points for both model families, beyond what random annotator splits produce. In logistic regression, weighting the two annotator groups equally does not remove this dependence; whether BERT behaves the same is untested. The code, the exported model and the infrastructure are published as one tested system, so that others can rebuild the platform and examine the claim.

## Data and code availability

Code, results, the trained logistic-regression model and a demo are at https://github.com/232069shuja/devops-lab. The corpus is available from the Hugging Face hub as ucberkeley-dlab/measuring-hate-speech.

## References

- [6] H. Al Kuwatly, M. Wich, and G. Groh, "Identifying and measuring annotator bias based on annotators' demographic characteristics," in *Proc. Fourth Workshop on Online Abuse and Harms*, 2020, pp. 184-190.
- [2] D. Borkan, L. Dixon, J. Sorensen, N. Thain, and L. Vasserman, "Nuanced metrics for measuring unintended bias with real data for text classification," in *Companion Proc. World Wide Web Conf. (WWW)*, 2019, arXiv:1903.04561.
- [12] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in *Proc. NAACL-HLT*, 2019, arXiv:1810.04805.
- [1] L. Dixon, J. Li, J. Sorensen, N. Thain, and L. Vasserman, "Measuring and mitigating unintended bias in text classification," in *Proc. AAAI/ACM Conf. AI, Ethics, and Society (AIES)*, 2018, pp. 67-73.
- [5] T. Giorgi, L. Cima, T. Fagni, M. Avvenuti, and S. Cresci, "Human and LLM biases in hate speech annotations: A socio-demographic analysis of annotators and targets," in *Proc. Int. AAAI Conf. Web and Social Media (ICWSM)*, 2025, arXiv:2410.07991.
- [4] N. Goyal, I. Kivlichan, R. Rosen, and L. Vasserman, "Is your toxicity my toxicity? Exploring the impact of rater identity on toxicity annotation," *Proc. ACM Hum.-Comput. Interact.*, vol. 6, no. CSCW2, Art. 363, 2022, arXiv:2205.00501.
- [24] C. J. Kennedy, G. Bacon, A. Sahn, and C. von Vacano, "Constructing interval variables via faceted Rasch measurement and multitask deep learning: a hate speech application," 2020, arXiv:2009.10277.
- [7] M. A. Khan, "Determination of toxic comments and unintended model bias minimization using deep learning approach," 2023, arXiv:2311.04789.
- [3] M. Sap, S. Swayamdipta, L. Vianna, X. Zhou, Y. Choi, and N. A. Smith, "Annotators with attitudes: How annotator beliefs and identities bias toxic language detection," in *Proc. NAACL*, 2022, pp. 5884-5906.
- [20] A. M. Davani, M. Díaz, and V. Prabhakaran, "Dealing with disagreements: Looking beyond the majority vote in subjective annotations," 2021, arXiv:2110.05719.
- [8] T. Davidson, D. Warmsley, M. Macy, and I. Weber, "Automated hate speech detection and the problem of offensive language," in *Proc. Int. AAAI Conf. Web and Social Media (ICWSM)*, 2017, arXiv:1703.04009.
- [14] T. Davidson, D. Bhattacharya, and I. Weber, "Racial bias in hate speech and abusive language detection datasets," in *Proc. Third Workshop on Abusive Language Online*, 2019, arXiv:1905.12516.
- [23] N. Deng, X. F. Zhang, S. Liu, W. Wu, L. Wang, and R. Mihalcea, "You are what you annotate: Towards better models through annotator representations," in *Findings of EMNLP*, 2023, arXiv:2305.14663.
- [22] E. Fleisig, R. Abebe, and D. Klein, "When the majority is wrong: Modeling annotator disagreement for subjective tasks," 2023, arXiv:2305.06626.
- [9] A.-M. Founta et al., "Large scale crowdsourcing and characterization of Twitter abusive behavior," 2018, arXiv:1802.00393.
- [21] M. L. Gordon, M. S. Lam, J. S. Park, K. Patel, J. T. Hancock, T. Hashimoto, and M. S. Bernstein, "Jury learning: Integrating dissenting voices into machine learning models," in *Proc. CHI Conf. Human Factors in Computing Systems*, 2022, arXiv:2202.02950.
- [15] P. Röttger, B. Vidgen, D. Nguyen, Z. Waseem, H. Margetts, and J. B. Pierrehumbert, "HateCheck: Functional tests for hate speech detection models," in *Proc. ACL*, 2021, arXiv:2012.15606.
- [17] D. Kumar et al., "Designing toxic content classification for a diversity of perspectives," 2021, arXiv:2106.04511.
- [19] P. Röttger, B. Vidgen, D. Hovy, and J. B. Pierrehumbert, "Two contrasting data annotation paradigms for subjective NLP tasks," in *Proc. NAACL*, 2022, arXiv:2112.07475.
- [13] J. H. Park, J. Shin, and P. Fung, "Reducing gender bias in abusive language detection," in *Proc. EMNLP*, 2018, arXiv:1808.07231.
- [18] V. Prabhakaran, A. M. Davani, and M. Díaz, "On releasing annotator-level labels and information in datasets," 2021, arXiv:2110.05699.
- [10] M. Sap, S. Gabriel, L. Qin, D. Jurafsky, N. A. Smith, and Y. Choi, "Social bias frames: Reasoning about social and power implications of language," in *Proc. ACL*, 2020, arXiv:1911.03891.
- [11] B. Vidgen and L. Derczynski, "Directions in abusive language training data: Garbage in, garbage out," *PLoS ONE*, vol. 15, no. 12, Art. e0243300, 2020, arXiv:2004.01670.
- [16] X. Zhou, M. Sap, S. Swayamdipta, N. A. Smith, and Y. Choi, "Challenges in automated debiasing for toxic language detection," in *Proc. EACL*, 2021, arXiv:2102.00086.
