# Imbalanced Classification through the Lens of Spurious Correlations

- **Key:** arxiv-2510.27650
- **Authors / organisation:** Jakob Hackstein, Sidney Bender; Machine Learning Group, TU Berlin (work supported by the BASLEARN joint laboratory with BASF)
- **Date:** 2025-10 (v1 2025-10-31)
- **Link:** https://arxiv.org/abs/2510.27650
- **Kind:** paper
- **Read from:** full text (6-page workshop-length paper: abstract, §1 Introduction, §2 Theoretical Motivation, §3 Method with Algorithm 1, §4 Experiments with both subsections, §5 Conclusion, complete reference list; figures read through their printed captions only)
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Standard treatments of class imbalance are loss- or data-reweighting schemes that push the classifier to get minority examples right. The authors argue this leaves the real problem untouched: with very few minority examples the minority class is *underspecified*, so the classifier has no data telling it which features actually define the class, and it fills the gap with whatever surface cue happens to separate the handful of minority examples from everything else. They call that a Clever Hans solution and want to handle it as a spurious-correlation problem rather than as a sampling problem. The stated aim is twofold: show empirically that imbalance is a mechanism that *generates* spurious reliance, and remove the reliance by correcting the classifier's behaviour rather than its class weights. The work is a short workshop contribution and is explicit that it is a first step.

## What they studied

Binary image classifiers: ImageNet-pretrained ResNet18, trained on three datasets — Camelyon17 (histopathology patches, from WILDS, with hospital source site as a natural confounder), and C-Smile and C-Male (CelebA binarised to smiling and to male). Dataset instances are composed by fixing minority class size (n = 100 or 200) and imbalance ratio (k = 10, 20 or 30). The unit of analysis is the **whole classifier's decision strategy**, accessed indirectly as the set of feature changes a counterfactual explainer needs in order to flip its prediction; no unit inside the network is ever read.

## How they did it

The argument is set up analytically first: with n minority examples and two features, one causal and one independent of the label, an arbitrary feature matches all n positives with probability that halves for every extra positive, so tiny n lets noise look perfectly predictive; surplus negatives do refute such features, but only up to the point where heavier imbalance starts distorting feature learning. The method, Counterfactual Knowledge Distillation, takes a base classifier trained on the imbalanced set, samples a subset of examples, has a counterfactual explainer (a smooth counterfactual explorer) generate for each one a minimally altered image that the classifier itself would relabel, and then asks a **teacher** for the true label of each altered image. If the teacher relabels too, the manipulated feature genuinely decided the class; if the teacher keeps the original label, the classifier was reading a spurious cue, and that example is recorded as such. The annotated counterfactuals are merged into the training set and the classifier is fine-tuned on the union, so the teacher's judgement is distilled back into it. Baseline classifiers use cross-entropy with L2 regularisation and early stopping, with batch-balancing as the arm that CFKD corrects; comparison is against naive cross-entropy, cross-entropy plus batch-balancing, and Focal Loss. In these experiments the teacher is an oracle classifier trained on a well-conditioned version of the same data, standing in for a domain expert. One thousand samples are explained per correction run.

## What counts as an explanation here

A **counterfactual test on behaviour**: an altered input plus a teacher's verdict on whether the alteration should have changed the label. A disagreement between the classifier's flip and the teacher's refusal is read as the classifier relying on a confounding feature. The explanation is diagnostic and local (one example, one altered input) and is not attributed to any internal unit — no neuron, direction or circuit is named. It is meant to be actionable rather than complete: each false counterfactual is a training point that removes the cue's predictivity.

## How they judged success

F1 score on the held-out set, tabulated across three datasets x two minority sizes x three imbalance ratios x four training arms. A separate controlled simulation reads **average group accuracy** across the four target-by-confounder cells, with two-dimensional embeddings of those cells inspected visually as the imbalance ratio increases. There is no random-cue or shuffled-cue control, no test of the corrected classifier on a set where the confounder is rebalanced against the label, and no significance testing or seed spread is printed.

## What they found

In the controlled simulation with a 90%-versus-10% confounder prevalence and n = 100, group accuracy moves non-monotonically with imbalance ratio: 80.6 at k = 1, 80.7 at k = 5, 82.5 at k = 10, 84.4 at k = 20, then back down to 80.8 at k = 30. The authors read the rise as surplus negatives refining features away from the confounder and the fall as severe imbalance damaging training, which is the diminishing-returns trade-off their analysis predicted. In the main table, cross-entropy alone degrades as k grows, batch-balancing helps slightly, and CFKD gives the best F1 in most cells — for example 89.6 against 83.3 for Focal Loss and 77.6 for cross-entropy plus batch-balancing on C-Smile at n = 100 and k = 10, and 92.0 against 90.6 and 87.8 on Camelyon17 at the same setting. The margin shrinks as the minority class grows: at n = 200 the same C-Smile cell reads 88.0 against 83.5 and 85.0, and on C-Male at n = 100 the margin over the uncorrected batch-balanced arm narrows from 8.0 F1 at k = 10 to 3.4 at k = 20.

## Limits and open problems they name

The experiments are binary image classification only, and the authors say so. The teacher is an oracle model rather than a human expert, so the "true label" of a counterfactual is itself a model's judgement — the correction can only be as good as that oracle, and a wrong oracle would distill its own spurious reliance back in. The comparison set is deliberately thin: Focal Loss is the only advanced reweighting baseline, chosen "intentionally" so the effect is isolated, and no debiasing method that already targets spurious correlations (group robust optimisation, last-layer retraining from the spurious-correlation literature) is run against it. Nothing is reported on calibration, on how many counterfactuals are true versus false in each run, or on what fraction of the explaining budget the correction needs.

## What we take from it

- **Warning: imbalance is a generator of exactly the failure our audit battery tests for.** The analysis in §2 is the cleanest short statement in the folder of *why* a tiny positive class produces a cue that looks perfectly predictive: the probability that an independent feature aligns with every minority example halves with each example added. For us the reading is that a probe fitted on a small class has a measurable, computable chance of being a surface-cue detector before any data is collected, and that number is worth printing beside the probe's accuracy.
- **Method: the true/false counterfactual split is a labelling scheme, not a judgement — and that is the good part.** An altered input is either relabelled by the reference or not, so each counterfactual carries a mechanically determined status. This is the folder's crossed-design rule (run 1064) in its cheapest form: the perturbation and its expected outcome are fixed by construction, and the model is only asked to agree or disagree.
- **Warning (second, and it is about this paper's own evidence): the score never asks whether the spurious cue was actually removed.** Every number is F1 on the same held-out distribution, so the correction could improve the minority class by learning a different shortcut and the table would not show it. Read beside run 1064's counterfactual battery — delete, shuffle or substitute the governing cue and require the score to move — this paper is the negative example: it has a perturbation that identifies a cue but no test that the cue is gone afterwards.
- **Warning (third): the teacher-oracle assumption is unpriced.** The correction distils the oracle's behaviour, so a false counterfactual is defined relative to that oracle's beliefs. The paper says this in passing; for us the mechanical form is that any reference-labelled correction reports the reference's own agreement rate on the corrected set, otherwise a correction cannot be distinguished from a transfer of one model's bias to another.
- **Concrete baseline to reuse: average group accuracy across the target-by-confounder cells, tracked while the confound's prevalence is fixed and only the imbalance ratio changes.** It costs four numbers per run and it is the only measure in the paper that can order the conditions against each other rather than against a single aggregate.

## Tags

unit: whole-model
form: replacement-model | probe
method: other | probing
eval: downstream-task | ablation
goal: debugging | understanding
