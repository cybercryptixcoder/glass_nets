# Self-Consistent Mixture Marginals for Lookahead Active Learning and Experimental Design

- **Key:** arxiv-2612.01381
- **Authors / organisation:** Andreas Kirsch (single author; no institutional affiliation printed)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.01381
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Methods that decide which label or which experiment to run next often ask a counterfactual question: what would the model look like, and what would it predict, if we trained it on this candidate with this imagined outcome? Simulating that refit is expensive, and the resulting conditional predictions have to be scored against something that plays the role of the unchanged baseline. In exact Bayesian inference there is only one defensible baseline — the model's own average over all imagined outcomes, which equals its current prediction — and the baseline can be filled in for free. Once refits are approximate, that identity collapses, and practitioners fill the baseline in with a separately supplied reference instead. The authors ask what that substitution actually costs, when it changes which candidate is chosen rather than merely how large the scores are, and whether a self-consistent alternative is available at the same compute. The larger goal is a small, sound default for a widely reused scoring convention.

## What they studied

No trained neural model is the object of study. The unit of analysis is an acquisition score: for a candidate or design x, a set of hypothetical conditionals q(x,a) over an outcome variable with weights w(x), and the reference distribution each conditional is measured against. The empirical settings are a small dropout CNN on a custom MNIST split, a dropout head on frozen ResNet18 features for three CIFAR-10 classes, a dropout MLP on five fixed GeneDisco assays, three low-dimensional Bayesian experimental-design simulators (source location, pharmacokinetics, SIR), and a synthetic random-Fourier-feature regression used as a ranking reference. The quantities compared are expected-KL scores against two kinds of reference (the conditionals' own mixture versus a separate current or independent marginal), the entropy-difference variant of the same score, and Monte Carlo estimators of mutual information under fixed versus split draw budgets.

## How they did it

They define the mixture score as the average divergence between each conditional and the weighted average of all the scored conditionals, and the naive score as the same average against a separately supplied marginal — the pre-update model, a cached approximation or a second sample bank. A short proof (the information-radius decomposition) shows the naive score equals the mixture score plus the divergence from the mixture to the separate reference, which is nonnegative, so any candidate whose refits move their common average away from the current model is inflated by exactly that drift. A second proposition gives the exact pairwise condition for the inflated score to reverse a ranking, and notes that a drift identical across candidates shifts every score equally and cannot change any ordering.

The entropy-difference form is treated separately, because substituting the current marginal into an entropy subtraction is not the same operation as substituting it into expected KL: the difference carries a signed offset between the current marginal's entropy and the mixture's entropy, which can be large and positive for candidates where refits merely sharpen the same prediction for every imagined outcome.

Empirically they hold the conditioner fixed and change only the reference marginal, so each pair of arms differs in one choice. Image results come from target-side lookahead refits: instead of refitting on every candidate (which would need roughly half a million refits per round on CIFAR-10), they refit on a sample of targets under each imagined label and forward-pass the whole candidate pool. Gene screening uses the GeneDisco fantasy-dataset loop with twenty joint refits per score, comparing a mixture of those twenty predictions against naive arms that keep nineteen refits and spend the remaining budget on current-model samples. Bayesian design reuses all posterior draws as both conditionals and reference, against naive and prior-contrastive baselines that split the same total draw budget between an outer and an inner bank. Diagnostics isolate drift: on saved MNIST states they measure how far refits move predictions on distractor digits versus target digits, compare the spread of drift across the pool with the gap between the top two mixture scores, and add controls that acquire by drift alone or replace the reference with an averaged continuation on the observed labels only. All intervals are paired, unadjusted 95 percent t-intervals over seeds, seed blocks or design trajectories; refit and non-refit arms are explicitly not matched for compute.

## What counts as an explanation here

An algebraic decomposition with a stated scope: the acquisition score is split into the part that measures variation across imagined outcomes and the part that measures movement or mismatch of their average, and the claim is that the second part is what breaks rankings, not that it is always large. It is a repaired estimator rather than a description of a network — it explains a scoring convention and predicts, per candidate, how much a wrong reference can inflate or deflate the score. It predicts nothing about what any model represents, and the authors are explicit that self-consistency does not make approximate refits exact or improve global posterior accuracy.

## How they judged success

Metrics: test negative log-likelihood and accuracy on held-out target digits and classes for image active learning; top-one-percent hit recall and twenty-cluster coverage for gene screening; an amortised sequential policy information score for Bayesian design; Spearman rank correlation against a high-draw reference EPIG and top-one regret for the synthetic diagnostics; and predictive joint divergences against a two-hundred-thousand-draw reference for the accuracy-versus-acquisition agreement question. Baselines: random acquisition, BALD, EPIG without refits, predictive entropy, candidate-side refits restricted to twenty subsampled candidates, an unclipped current-marginal entropy score, and released DiscoBAX. Controls: drift-only acquisition, a null-refit reference built from continuations trained on observed labels alone, equal-component denominators, equal-sample gene arms that spend the whole budget on naive scoring, and a compute-matched comparison of eight-member refits against a 392-member current ensemble.

## What they found

On the synthetic construction the drift is exact and the ranking flips: a candidate whose two conditionals identically sharpen a prediction scores zero under the mixture and larger than a binary label's information bound under the naive reference; the fitted bimodal example removes about 0.331 nats of drift and takes the naive score to 1.00894, past the 0.693-nat ceiling for a one-bit label, while the mixture score stays at 0.67834.

On MNIST the mixture arm beats the naive arm on both the noisy and clean tasks, by 0.386 and 0.465 nats of average held-out NLL and by 10.58 and 9.16 points of accuracy, and it also beats random, BALD and no-refit EPIG; the naive arm resolves no average gain over any zero-refit baseline despite running hundreds of hypothetical refits per round. On CIFAR-10 the warm-start pair is unresolved (67.70 against 67.90 percent), while the scratch-refit pair separates: naive falls to 65.82 percent and the mixture holds warm-start accuracy at 67.95 percent (2.13 points, 52 of 70 seeds). Under warm-start CIFAR the current-marginal entropy score collapses to 56.53 percent, trailing the mixture KL arm by 11.17 points, and every entropy-minus-KL interval excludes zero.

On the saved MNIST states the mechanism is visible: refits move predictions one and a half to two times as far on distractor digits as on target digits, the pool-wide range of drift (about 1.04 nats) dwarfs the top-two gap in the mixture score (about 0.005 nats), drift correlates positively with the mixture score across the pool (0.79 to 0.82), and naive scoring still picks the pure drift maximiser in roughly nine of ten states. Under warm-start CIFAR the opposite regime holds — drift correlates 0.93 with the mixture score, acquiring by drift alone beats random by 13.06 points and still trails the mixture by 3.36 — which is the paper's account of when the substitution is benign.

In gene screening the mixture arm reaches 5.00 percent mean hit recall over 32 to 800 genes against 4.57 for the equal-sample naive KL arm, with the gain concentrated on two assays and reversing on one (SARS-CoV-2, 0.22 and 0.26 points the other way); the current-marginal entropy arm loses roughly half of the gain over random. In design at one hundred draws per acquisition, reusing all draws beats a fifty-fifty split on source location under all three posteriors (0.638 to 1.350 nats) and on SIR with the Laplace posterior; fifty-three of seventy-two other contrasts are unresolved. The compute-matched diagnostic finds the allocation effect is mostly marginal count and self-inclusion: against a hundred-component independent marginal, thirty-four of thirty-six contrasts are unresolved.

Two negative results are printed prominently: an ensemble with twentyfold lower predictive joint divergence than the refit mixture has lower EPIG rank correlation, and a misspecified update stays wrong under both scoring conventions.

## Limits and open problems they name

One author, one recipe per domain; image loops use targeted splits on frozen features and do not match refit against non-refit runtime; gene results come from five fixed assays on one MLP with one assay reversed and cluster coverage noisier than recall; design results come from three low-dimensional simulators at equal draw budgets rather than equal time, with gains vanishing once marginal banks saturate; self-inclusion and a larger bank are confounded in the design experiments (the equal-denominator control is the partial separation); the extended sample sizes were grown from smaller pilots and all diagnostics are marked exploratory; and extending the mixture construction to high-dimensional continuous targets remains open. The paper also discloses a concurrent independent derivation of the same decomposition for candidate-side EPIG.

## What we take from it

A **measure and its audit**: whenever a quantity is scored against a reference, write the score as the self-consistent part plus the divergence to the reference and report the second term per unit, because a positive correlation between drift and the score across candidates is no protection at all against a ranking that is driven by drift.

A **warning about refitting our own readouts**: if a probe's value is computed after an approximate updating step, the target of the comparison must be the average over the imagined outcomes, never the model before the step — otherwise units whose updating merely sharpens them in the same direction score as informative.

A **pairing habit we should copy**: hold the upstream recipe fixed and change exactly one choice, so the reported difference is attributable; and report the unresolved pairs beside the resolved ones rather than the average over settings.

A **demoted-mechanism caveat**: a theoretical gain can be almost entirely a budget artefact, and only a matched-denominator control says so — the same distinction between a mechanism and its procurement that our intervention claims keep needing.

## Tags

unit: whole-model
form: description
method: other
eval: downstream-task | prediction/simulation | benchmark
goal: evaluation-of-methods | understanding
