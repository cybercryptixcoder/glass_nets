# The Representational Limit of Scalar Interactions: An Interventional Decomposition

- **Key:** arxiv-2606.19410
- **Authors / organisation:** Potito Aghilar, Sabino Roccotelli, Stanislao Fidanza, Vito Walter Anelli, Tommaso Di Noia (Polytechnic University of Bari); Sebastiano Stramaglia (University of Bari Aldo Moro)
- **Date:** 2026-06-17
- **Link:** https://arxiv.org/abs/2606.19410
- **Kind:** paper
- **Read from:** full text (arXiv PDF v1, no HTML build exists: abstract, Sections 1-6 including Limitations and Conclusion, Sections 3.1-3.4 read with every equation, Tables 1-6 and 7-14 read cell by cell, Appendices F (theorem verification harness) and H (experimental details, background-sensitivity ablation, grid-resolution ablation, power analysis) read in full; reference list skipped; no figure inspected as an image, no value taken off a plot)
- **Relevance to us:** 3 (central)

## What they wanted, and why

Explainability methods that report one signed number per pair of features - synergy if
positive, redundancy if negative - treat cooperation between features as a single
quantity. The authors argue this is not merely noisy but the wrong output space: a single
number cannot jointly hold how much predictive value a feature adds alone, how much it
duplicates another, and how much it only adds in company. Their larger goal is an audit of
a deployed model rather than a description of one: what the network actually uses when a
group of its components is removed, measured by intervention rather than by observation.
The paper is a theorem-giving paper as much as an empirical one - the conflation claim is
proved on a minimal third-order case before any experiment is run.

## What they studied

Three settings, one estimator. Tabular: two-layer MLPs trained on a three-way XOR
structural causal model with a spectator feature, an XOR+AND model with mixed order, and a
synthetic dataset with known per-feature roles (a redundant pair, a two-way synergy pair, a
unique feature, a three-way synergy triplet). Vision: DenseNet121 on the annotated
ChestX-ray14 subset (n = 880), unit of analysis a patch on a 14 x 14 grid (196 features).
Language: GPT-2 small (124M, 12 layers x 12 heads) on Indirect Object Identification, unit
of analysis an **attention head**, with ten heads chosen by mechanistic role and a full
26-head extension. The unit throughout is a **coalition of features** and the quantity
decomposed is the loss of the model when that coalition is masked and the rest is filled
from a background distribution.

## How they did it

The estimand is an interventional coalition loss: take the input, zero out the features
not in coalition S through a mask, fill them with draws from a background distribution
built from held-out reference data, and average the model's loss. The model is never
retrained - this is the paper's main difference from the physics decomposition it adapts,
which asks what a retrained model could learn from a subset. For each feature they define
a leave-one-covariate-out gain in a context coalition, then take three points across all
contexts: the gain with the empty context (first order), the minimum gain over contexts
(uniqueness U), and the maximum gain (total capacity). Redundancy is first-order minus the
minimum; synergy is the maximum minus first-order; the three add up exactly to the total.
Pair-level interactions come from the diamond mixed difference over four nested coalitions
(with neither, with i, with j, with both), and the four are evaluated on the **same
background batch** so their noise cancels - the paper proves a covariance condition under
which this strictly beats four independent batches at equal compute. Because the coalition
lattice is exponential, they keep a table of coalition losses with online mean and variance
and an epsilon-greedy/soft-exploration sampler that early-stops when a confidence interval
is narrow enough. Baselines are five signed pair indices computed exactly with a Shapley
library on the same prediction function, plus three higher-order interaction methods, all
under the same masking semantics.

## What counts as an explanation here

A **per-feature triple** (uniqueness, redundancy, synergy) plus the first-order score,
read as a mechanism profile rather than a sign, with a per-pair interaction map on top. It
is partial by design and framed as a fidelity audit of a fixed predictor under a named
background intervention, not as a claim about what the model could learn or a uniquely
correct decomposition. Prediction is limited: the paper states the guarantees are
conditional on the background distribution, and the only predictive content is the bias
direction under partial enumeration (an estimated uniqueness is then an upper bound).
There is no forward model and no per-prompt prediction.

## How they judged success

Three pre-declared falsification targets. (1) On the tabular models, a **conflation ratio**
for each baseline: total mechanism magnitude visible to the decomposition divided by the
baseline's scalar pair score, with one-sided Wilcoxon tests across five seeds and a
family-wise Bonferroni correction over eight baselines; the criterion was pre-registered at
a tenfold ratio. (2) On ChestX-ray14, three metric families compared against GradCAM,
Integrated Gradients, vanilla gradient and a random map - Pointing Game, IoU at a
15-pixel threshold, and **deletion AUC** - with paired Wilcoxon tests and Bonferroni
across the metric family, plus an explicit power analysis. (3) On GPT-2 IOI, exhaustive
enumeration of the 1,024 coalitions over ten heads, five prompt seeds, with role-level
predictions stated before the run and a negative control requiring the first-order score
to reproduce mean-ablation activation patching. Every theorem also ships with an empirical
verification harness, and the background-distribution choice is ablated (uniform binary
against empirical resampling).

## What they found

The conflation is exact where the theorem says it should be. On the three-way XOR model the
oracle predictor gives zero pair scores for faithful indices and pair values of plus or
minus one quarter for projective ones, while the decomposition returns (0, 0, 0.5) for each
active feature; the theorem is checked on all sixteen binary instances across six
independent checks (96 tests). On trained networks the conflation ratios run from about 320
fold for the strongest faithful index to about 412 fold for the most projective ones on the
XOR model, and about 103 to 111 fold on XOR+AND, all at the smallest attainable test p;
the three higher-order baselines are also conflated, at roughly 14, 20 and 108 fold. On the
synthetic dataset recovery is strong for uniqueness (Pearson 0.978 +- 0.022) and per-pair
synergy (0.912 +- 0.058) but weak for per-feature redundancy (0.185 +- 0.464).
On GPT-2 IOI the first-order score reproduces activation patching exactly (a stated
algebraic identity, Spearman 1.000), and the heads that patching cannot see carry large
pair-level synergy: head 10.0 has first-order -0.235 but synergy +1.018, head 9.9 -0.052
against +0.586, head 4.11 -0.020 against +0.461. Within-role pairs of S-inhibition heads are
mildly synergy-dominated (0.200 against 0.039) and the strongest redundancy is the
duplicate-token/induction pair (0.000 against 0.226). At 26 heads, 204 of 325 pairs are
net synergistic and 121 net redundant. On ChestX-ray14 the picture is openly mixed: Pointing
Game is statistically indistinguishable from GradCAM (+0.018, p = 0.140), IoU@15 shows a
small significant deficit (-0.008), and deletion AUC is substantially better (0.332 down to
0.269, p = 1.61e-78) - and the authors note that vanilla gradient and Integrated Gradients
both beat GradCAM on Pointing Game while GradCAM beats them on deletion AUC, so the
saliency ranking itself inverts with the metric.

## Limits and open problems they name

All guarantees are conditional on the background distribution, which the authors call
estimand-defining and therefore something to report, not to average over. Under partial
coalition coverage an estimated uniqueness is an upper bound, not an estimate. The vision
result is coarse-grid and they say so in the same breath as the win. Compute is K times the
number of visited coalitions in forward passes, so the method buys its statistics with
inference. Theorem 3's variance gain holds only under a covariance condition that they
report failing on the XOR model itself (variance ratio below one) while holding on both
real settings. A coupon-collector analysis of the adaptive sampler is deferred to future
work, as are finer coalition grids and sub-Gaussian refinements for unbounded losses. The
redundancy channel is the weak one empirically, and negative uniqueness is interpreted
mechanistically rather than as an error, with a two-standard-error sign test on the
across-seed spread offered as the only evidence for that reading.

## What we take from it

**(a) An object, and it is the cheapest route to the joint-vs-single claim this folder keeps
circling.** The triple (unique, redundant, synergistic) is computed from three statistics
of one table - minimum, empty-context and maximum leave-one-out gain - and the table
itself is what a patching study already builds. Any folder entry that reports "a head that
patching misses still matters" can be upgraded to "it matters only in company, by this
much" without a new instrument. **(b) A control we can run today: the same-background-batch
coupling.** Averaging the four nested coalitions over the *same* background draws rather
than fresh draws per coalition is a variance trick with a stated condition and a boundary
test; our own patching code can adopt it as a one-line change and report the variance ratio
before and after. **(c) A prerequisite for any signed interaction number: quote the output
space.** The 320-to-412 fold conflation ratio on a model where the answer is known exactly
is the sharpest demonstration in this folder's reading that a single signed score can carry
a fraction of the mechanism - and the fact that higher-order baselines still land at 14 to
108 fold is the warning that a larger codomain is not a decomposed one. **(d) A mixed-outcome
reporting habit worth copying wholesale:** the vision arm reports a win, a tie and a loss in
one sentence with all three p-values, and names the other baselines that beat the primary
comparison on one metric and lose on another. **(e) A warning about our own verification
habit:** the strongest internal check here - first-order score equals activation patching at
Spearman 1.000 with zero spread across seeds - is an identity, not evidence, and the paper
says so; an agreement that cannot vary is not a validation.

## Tags

unit: feature | head | layer
form: causal-abstraction | probe | graph
method: patching | ablation | attribution | decomposition | other
eval: ablation | faithfulness | benchmark
goal: understanding | evaluation-of-methods
