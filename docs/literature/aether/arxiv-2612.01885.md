# Uncertainty-Aware Classifier Accuracy Prediction under Prior Probability Shift

- **Key:** arxiv-2612.01885
- **Authors / organisation:** Lorenzo Volpi (University of Pisa, Dipartimento di Informatica; ISTI-CNR), Alejandro Moreo and Fabrizio Sebastiani (Istituto di Scienza e Tecnologie dell'Informazione, Consiglio Nazionale delle Ricerche, Pisa)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.01885
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Cross-validated accuracy is the usual answer to "how well will this classifier do on new data", and its validity rests entirely on the new data being drawn like the old data. Under prior probability shift — the label mix changes while what each class looks like does not — that assumption fails. The authors want an accuracy estimate for unlabelled target data that is not a naked point number: they want every estimate accompanied by an interval whose width means something. The stated larger goal is honest reporting when the caller's data has drifted, and the paper is explicitly an extended version of an earlier workshop paper whose Bayesian arm lost to resampling, then won after the extensions.

## What they studied

Fifteen tabular datasets from the UCI repository, selected through QuaPy: the five largest binary and ten largest multiclass ones, with instance counts from 830 (mammographic) to 1,024,749 (poker_hand), 5 to 617 features, and 2 to 26 classes. Five off-the-shelf classifiers are the things whose accuracy is being predicted — logistic regression, k-nearest neighbours, an RBF SVM, an MLP and a random forest, all at scikit-learn defaults. The unit of analysis is not a neuron or a feature: it is the **class-conditional prediction matrix** C, whose entry (i,j) is the probability the classifier predicts class i when the truth is class j, plus the target prevalence vector π^Q.

## How they did it

Everything turns on one invariance: under prior probability shift the class-conditional behaviour of any fixed function of the input is the same in the source and target distributions, so the confusion structure learned on labelled data transfers to the target and only the class weights move. They first show algebraically that this makes cross-validated accuracy biased by exactly the diagonal of C dotted with the prevalence change, and that the bias vanishes only in degenerate cases — a classifier with no correct predictions, or recalls that are identical across classes. Then they build two families. The resampling family (SQS) trains a separate surrogate quantifier on a held-out slice of validation data to estimate the target class mix, then resamples labelled validation points class-by-class until the resampled mix matches that estimate, evaluates the classifier on those resamples, and reports the mean and a percentile interval; two variants bootstrap the prevalence estimate itself, or make the match soft by keeping the fraction of candidate resamples whose *predicted* mix sits closest to the predicted target mix in L1. The Bayesian family (BayCAP) writes an explicit multinomial model of the labelled validation counts and the unlabelled target prediction counts, puts priors on the prevalences and on the confusion columns, and pushes the posterior over contingency tables forward through whatever evaluation measure is wanted. Four variants add increasing detail: population-level only; a finite-sample label-sampling layer that draws the realised target table conditional on the crisp predictions; a hierarchical prior that learns a common recall level and its spread instead of shrinking every recall toward one over the class count; and a kernel-density version that models the full score vectors rather than the crisp decisions. Priors are set to uniform by default, and posterior spread is calibrated by a temperature chosen on validation data only.

## What counts as an explanation here

A **probabilistic model with explicit, named sources of uncertainty**, not a description of the classifier's internals. Each method declares what it treats as fixed and what it treats as random: whether estimation error in the confusion matrix is propagated, how target prevalence uncertainty is represented (fixed estimate, bootstrap, approximate matching, posterior), and how finite-sample performance is represented (labelled resampling, selected resamples, or sampled target labels). It is deliberately partial — the paper never says why a classifier makes a particular error, only how much accuracy to expect and how sure that number is — but the model is generative and does predict: it produces a distribution over accuracy for a chosen target sample size.

## How they judged success

Two axes, evaluated together. Point estimates are scored by **absolute error** between predicted and realised accuracy on 100 test sets of 1,000 points each, drawn under the Artificial Prevalence Protocol (prevalence vectors uniform on the simplex, points sampled from the held-out test split to match). Intervals are scored by **coverage** — the fraction of test sets whose realised accuracy falls inside the 95% interval — by **amplitude** (mean width), and by the **Winkler score**, which adds a penalty for misses scaled by the interval width, so a method cannot buy coverage with useless width. Eleven methods are ranked per dataset-classifier combination (75 combinations), significance is decided by a Wilcoxon signed-rank test, and the results are also given for macro-F1 and broken out by shift decile and by validation and target set size. Controls worth naming: informative priors are tested aligned, misaligned and uniform; quantities used for tuning (KDE bandwidth, temperature) are selected on validation data only.

## What they found

The density version, BayCAP-KDEy, is the most competitive method: best or statistically tied for best average rank on every classifier for both absolute error and Winkler score, and in the best group on 40 of 75 combinations for absolute error and 37 of 75 for the Winkler score. With macro-F1 as the target measure those counts rise to 48 and 41 of 75. The resampling family is solid on point error but weak on intervals: plain SQS produces the narrowest intervals of all (mean width 0.035) yet covers the truth only about 0.565 of the time, and bootstrapping the prevalence estimate lifts coverage to 0.641 at width 0.049, with at least 0.90 coverage on 22 of 75 combinations. Soft matching raises coverage to 0.782 but at width 0.117. The hierarchical Bayesian variant reaches at least 0.90 coverage on 56 of 75 combinations, against 31 for the population-level version. The baselines LEAP and AC have the lowest point error but poor interval quality: DoC, LEAP and AC all sit well below the nominal 0.95 coverage with small widths, and the authors read that as bootstrap intervals being poorly calibrated in general. As the target sample grows, most methods become *overconfident* — intervals narrow while coverage falls — with the hierarchical variant the exception. Tempering improves the density method's Winkler score in 76% of cases, and the selected temperature is usually above one, which says the untempered posterior was too narrow. Aligned priors help mainly when the target mix is strongly imbalanced. The Bayesian methods are roughly two orders of magnitude slower to train than the bootstrapped resampling arm and three orders slower than the average-confidence baseline, with most of that cost being the temperature calibration.

## Limits and open problems they name

Everything is conditional on prior probability shift holding, and the intervals say nothing about what happens when it is violated; covariate shift and joint sparse shift are named as future work. Coverage is still short of nominal for every method, including the best one, and Bayesian approaches are the ones that *can* be calibrated through tempering, which is offered as a direction rather than a solution. The density method holds its estimated class densities fixed, so uncertainty in that estimation is never propagated, and misspecification there may hurt both estimates and coverage. Their own diagnostic is blunt: coverage falls below 0.50 on 13 combinations for that method, including all five involving mammographic. Fitted quantifier variability is not propagated in the soft-matching variant, because retraining was judged too expensive. Some combinations require class-conditional resampling and so drop small classes up front. The comparison is tabular-only, with default hyperparameters, at one nominal level.

## What we take from it

- **A format.** Every estimate we publish for a black-box quantity should be a pair: the number, and an interval whose source of variability is written down (which fitted objects are held fixed, which are resampled, which get a posterior). Their three-axis table of "what each method treats as random" is the cheapest audit sheet a readout can ship, and it transfers directly to probe and patch estimates.
- **A scoring triple.** Coverage, amplitude and the Winkler score together, with a matched nominal level and a binomial null — a point-error win with under-covered intervals is a loss in this paper's accounting, and the baselines demonstrate exactly that.
- **A warning about our own readouts.** Interval narrowness is not confidence: as their target sample grew, nearly every method became more certain while being wrong more often. Any readout of ours whose variance estimate scales down with sample size without soaking up the estimator's own error will reproduce this.
- **A baseline discipline.** The strongest competitor (average confidence) is unbiased only under target-distribution calibration, which they cannot guarantee, so they recalibrate it first with a shift-robust method — the comparison is run against the strongest legal version of the rival, not the naive one.
- **A cheap negative result.** The chain rule that a shifted covariate-free score inherits stationarity means the whole problem reduces to one matrix and one weighting vector; when the gap between expected accuracies under two workloads is what we care about, that decomposition tells us in advance which comparisons can move at all.

## Tags

unit: whole-model
form: replacement-model
method: decomposition
eval: prediction/simulation
goal: evaluation-of-methods
