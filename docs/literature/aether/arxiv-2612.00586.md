# Can We Skip Validation? A Cross-Family, Cost-Aware Study of Generalization Measures for Model Selection

- **Key:** arxiv-2612.00586
- **Authors / organisation:** Nikolaos Nikolaou (sole author); Department of Physics and Astronomy, University College London
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.00586
- **Kind:** paper (benchmark)
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Generalization measures — numbers computed from a trained model and its training sample, with no held-out data — are the statistical form of our own ambition: score a model on quantities it carries internally. Prior large evaluations of them, though, looked only at deep networks and only asked whether a measure correlates with the generalization gap. The author argues that is the wrong target, because what selection needs is the test error of the model a measure would pick, that is, error on training data plus the gap to unseen data; a measure can follow the gap closely and still pick a loser. He therefore re-runs the whole question as a selection problem with a compute bill attached, and asks under which conditions any such measure can stand in for validation. The larger goal is a map of when an internal summary of a model substitutes for seeing it on new data — which is the same question our white-box project faces when we claim a probe or a weight statistic forecasts behaviour.

## What they studied

Not transformers: sixteen small classical and neural model families — logistic regression, RBF SVM, k-NN, kernel ridge, decision trees, random forests, gradient boosting, MLPs, CNNs (nine classification families) and seven regression families — on 89 datasets (synthetic sets with known noise, real PMLB sets, Fashion-MNIST), over 102,000 trained models. The unit of analysis is the **candidate set**: the handful of trained models from one family (or pooled across families) on one dataset, together with a scalar measure computed on each. A separate pretrained-extractor zoo of 66 feature extractors on seven target tasks is added later. The objects opened are therefore whole models and their training data, read through summary statistics — none of the internal structure of a network is opened.

## How they did it

Every measure is oriented in advance (lower predicts better) and never flipped after results. Each is scored two ways on each candidate set: Spearman rank correlation with test error across candidates, and **selection regret**, the test error of the measure's top pick minus the best candidate's, in test-error points. The reference is 5-fold cross-validation, with a single 10% or 20% hold-out, 2-fold CV, the .632+ bootstrap, prequential error and multi-fidelity (successive-halving) search as comparison baselines, each charged for its measured compute. Comparisons with CV are Holm-adjusted over every measure in a table; across tasks they use paired Wilcoxon tests and Friedman/Nemenyi analysis. The core explanation is algebraic: since test error is training error plus gap, a measure's correlation with test error is a variance-weighted mixture of its correlations with each, which yields an exact threshold on the ratio of gap spread to training-error spread. That threshold is then tested by intervention (flipping 0%, 15% or 30% of training labels; training MLP candidates to a fixed loss instead of a fixed epoch count; sweeping two model types through the interpolation threshold) and by three regime detectors. Learned combinations are trained leave-one-dataset-out and, before any new data were touched, frozen with hashed artefacts and eight hypotheses, then applied once to 18 unseen datasets.

## What counts as an explanation here

A closed-form accounting story plus a decision guide. The explanation of a measure's success or failure is not a description of what the measure computes but a decomposition showing that a gap-tracking measure can only rank test error correctly when the candidates vary more in their gaps than in their fit — with an exact threshold, a closed-form model for a single capacity path, and detectors of the regime that run before test data are seen. It is meant to be complete within its scope (candidate-set selection) and predictive: it forecasts the sign of a complexity measure's ranking, the effect of label noise, of fixed-loss training and of interpolation. It says nothing about why a particular model generalises.

## How they judged success

Spearman rank correlation with test error across candidates (mean over tasks), rank correlation with the gap (the prior literature's target, recorded for contrast), selection regret in test-error points, per-task win rate against CV, measured compute relative to 5-fold CV, paired Wilcoxon and Friedman/Nemenyi significance after Holm correction, bootstrap confidence intervals over datasets, five training seeds (with 83,463 additional models for seed variation), an externally computed test-noise ceiling on achievable correlation, and a pre-registered external test of eight frozen hypotheses. Detectors are judged by correlation with the true gap-variance share and by AUROC.

## What they found

**CV is the bar, and almost nothing non-resampling reaches it.** 5-fold CV reaches mean correlation 0.78 within families and 0.89 across them. No training-data-only measure matches it in general: only five situations allow a rival — exact shortcuts (closed-form leave-one-out for k-NN and kernel ridge, out-of-bag error for forests, evidence for GPs, all essentially free), training error on random forests, interpolating candidate sets, small noisy data or pretrained models, and regression trees. Across families the best non-resampling measure reaches 0.65 with a mean regret of 13.5 points against 1.1 for CV. A single 20% hold-out reaches 0.72 at 21% of CV's cost — better than every non-resampling measure tested, including the popular ones.

**Complexity measures rank candidates backwards.** Random-label fit, effective degrees of freedom, leaf counts, parameter counts, distance from initialisation and weight-norm products all correlate negatively with test error in most families (random-label fit -0.79 for random forests), yet correlate positively with the gap (distance from initialisation 0.75; tree leaves 0.90). Across 483 family-measure pairs, correlation with the gap and with test error are anti-aligned (Pearson r = -0.64). The reason is exact: among the 7,405 task-measure pairs that have the complexity signature, the rule reduces to whether gap spread exceeds training-error spread; below the half-share the measures rank correctly in 8% of pairs (mean -0.49), above it in 82% (mean 0.33). Realistic candidate sets span under- and over-fitting, which puts most of their variance in training error — and studies that train every network to a common loss collapse that variance, which is why complexity measures look good there.

**Interventions move the verdict exactly as predicted.** Flipping 30% of labels drops training error's correlation from 0.65 to 0.03 while CV, run on the same noisy labels, stays at 0.82. Retraining MLP candidates to a fixed loss shrinks the spread of training errors from 11.7 to 2.3 points and turns norm-based measures from -0.59 to 0.22. Past the interpolation threshold test error equals the gap by identity, and stability, flatness and norm measures come to rival CV (a random-features double-descent sweep: flip rate 0.89-0.90 against CV's 0.84), though over the whole sweep CV still selects better because those measures cannot tell you whether an under-parameterised candidate would have won.

**Regime detection works.** A hold-out-based estimate of the gap-variance share correlates 0.85 with the truth and reaches AUROC 0.97 externally for identifying gap-dominated tasks; a validation-free detector built from training-data-only statistics of the candidate set reaches AUROC 0.81 and lifts complexity measures' hit rate from 18% to 44% on flagged tasks.

**Combinations and pre-registration.** Meta-models over all measures close much of the gap to CV across families (0.64 to 0.81 internally, regret 7.6 to 3.01 points), and a depth-3 tree small enough to print recovers two thirds of that gain. But six of eight pre-registered hypotheses held and the two about learned combinations failed on 18 unseen datasets: the frozen meta-model reached 0.68 against training error's 0.63, not significant. Adding measures to CV never helped.

**Costs and the stress tests.** The .632+ bootstrap costs 2.9 times CV for the same ranking, f-CMI 2.6 times; a meta-model with refit-based measures costs about 9 times CV and still loses. Where candidates must still be trained, multi-fidelity search dominates every measure-based strategy (1.3 points of regret at 12% of CV's cost). Where they are already trained (choosing a pretrained extractor), a closed-form probe LOO reaches 0.79 at 1% of CV's cost and a learned combination of training-data-only scores matches CV (0.90 against 0.87). Under poisoning, no selection rule helps: label flips make CV optimistic by about 5 points, no measure exceeds AUROC 0.70 as an attack detector, and every backdoored model selected by CV or by measures has an attack success rate of 0.97-1.00.

## Limits and open problems they name

Networks are small and CPU-trained and the extractor zoo has seven related targets, so the learned-combination result there is in-domain; replication at GPU scale is named as the most important next step. Data splits and configurations were fixed across seeds. Several measures are simplifications (degrees-of-freedom proxies, diagonal Laplace approximation, the f-CMI estimator). The sign results for rank correlations assume Gaussian or elliptical candidate distributions. Three fixed attacks were studied, not adaptive ones. By his own pre-registered test, two of the paper's more practically attractive claims (learned combinations) do not survive transport to new datasets.

## What we take from it

A measure, a framing, and a warning.

- **Framing (score by what the readout selects, not by what it correlates with).** A readout of internal state that correlates well with the quantity we care about can still select worse than no readout, because the target is a sum of two terms the readout tracks unequally. Any readout we publish as a basis for a decision — which feature to steer, which circuit to keep, which checkpoint to trust — is scored by the decision it produces and the regret against an oracle, beside any correlation we report, because the two disagree here by r = -0.64 across 483 pairs.
- **Measure (the variance-share condition).** Before trusting an internal summary that is supposed to track a hard-to-measure quantity (in our case the effect of an intervention), report the share of the candidate set's outcome variance that the summary's own target explains, and state whether the summary can work given it. The exact threshold here is a reusable template: whenever a quantity is T = E + G, a proxy for G ranks T correctly only if G varies relatively more than E — and that condition is often detectable before the outcome is seen (AUROC 0.93 with a hold-out, 0.77 without one).
- **Method (intervene on the variance, not the method).** The cleanest evidence about which measures work came from interventions that changed the spread of the two components — label noise, fixed-loss training, a sweep through interpolation — rather than from new measures. For us: to find out what a readout actually reads, move the share of variance it is sensitive to, and predict the flip before running it (here 0.76 to 0.13, -0.59 to 0.22, all predicted by the decomposition).
- **Warning (pre-register and transport).** The paper froze artefacts and eight hypotheses and then applied them once to unseen datasets, and two failed. We should treat that as the standard for any predictive claim about readouts: freeze the rule, hash it, run it on rows it never saw, and report the failures beside the successes — and remember that an internal summary is most useful exactly where training is already sunk.

## Tags

unit: whole-model | layer | weights
form: description | probe
method: probing | ablation | other
eval: prediction/simulation | benchmark | downstream-task | evaluation-of-methods
goal: evaluation-of-methods | understanding
