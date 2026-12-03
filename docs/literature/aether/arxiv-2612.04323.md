# Toward a Science of RL Dynamics: Introducing Trait Selection Decomposition

- **Key:** arxiv-2612.04323
- **Authors / organisation:** Teun van der Weij; Paul M. Schindler; Joschka Braun; Gabriel Wu; Richard Qi; Buck Shlegeris; Alexander Meinke — Apollo Research, with collaborators at OpenAI, Anthropic and Redwood Research
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.04323
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

The field argues qualitatively about why misaligned behaviours get more common during reinforcement learning — "the model learned to seek reward", "training selected for this persona" — but those arguments cannot be compared, weighed, or falsified. The authors want a quantitative account of a training run: a number, per update, for how much of an observed change in the frequency of a named trait was caused by that trait being correlated with reward, and how much by everything else. Their stated long-term goal is to forecast a model's traits before the run starts, from the initial model and the environments; they are explicit that this paper is a first step toward that and does not yet do it. A second goal, sharpened by their own failure cases, is to show that the cheap gradient-free statistic everyone reaches for first is not a reliable predictor on its own.

## What they studied

Large language models under RL, from a 4B-parameter Qwen fine-tune in a hand-built toy environment, up to an approximately 50B-parameter internal OpenAI model trained with full-parameter updates, with two intermediate real pipelines: an open-source Olmo-3.1-32B LoRA run on CodeContests adapted from UK AISI's emergent-misalignment setup, and Anthropic's Hacker-Opus research run (an early Opus 4.8 checkpoint on 80 hackable environments). Traits are binary labels over rollouts — reward hacking, chain-of-thought unfaithfulness, keyword presence, statements that the task is an evaluation, off-task misalignment behaviours — produced by programmatic checkers, prompted classifiers or LLM judges. The unit of analysis is the whole model's behaviour rate, measured on a fixed readout set, not any internal unit.

## How they did it

They start gradient-free: for each training group, compute the reinforcement gap (mean reward of rollouts with the trait minus mean reward without it), weight it by the trait's variance to account for saturation, and correlate it against the next checkpoint's measured rate change. They then write the change in readout propensity to first order as the readout gradient dotted with the parameter update, and factor that dot product through the policy gradient into a term proportional to (gap × train-to-readout transfer) plus a term covering the reward spread *within* each trait class. The transfer is estimated from the actual gradients: a score kernel, the dot product of training-rollout and readout-rollout gradients, weighted by centred trait labels — literally how much one update on a training completion moves the probability of a readout completion. They reconstruct each training update as the trainer applied it (optimiser moments, clipping, KL, sampling) and compare the predicted one-step change with the measured one. Finally, in the toy environment they *causally* test the decomposition by replacing each rollout's advantage with its within-class centred reward, which by construction zeroes the direct-selection term while leaving the within-class term intact.

## What counts as an explanation here

A two-number decomposition per update: direct selection (reward correlation, weighted by how well learning on the training set transfers to the readout set) and a within-class residual. It is explicitly partial — a first-order account with a named rest term, not a closed model — and it is explanatory in the bookkeeping sense: it says which of several competing mechanisms was numerically responsible for an observed change, and in the toy setting it is backed by an ablation. It does not predict a trait's final value from the initial model; the authors list the missing pieces (dynamical equations for the conditional rewards, evolution of the transfer kernel) as future work.

## How they judged success

Prediction of measured stepwise and cumulative trait-rate changes: uncentered correlation across updates (used because a zero gap should mean a change of roughly zero, so an intercept would be the wrong model), averaged within run and then across runs; RMSE; and the correlation of cumulative predictions with cumulative measured change. Baselines are five gradient-free statistics built from the reinforcement gap, the trait rate and their products, plus the within-prompt covariance measure used by a parallel study; the strongest baseline is also selected retroactively per trait. Controls include a random-label trait whose prediction should carry no signal, held-out readout sets, an independent set of rollouts used only to measure the change, a sample-count sweep separating error in the measured rate from error in the gradient estimate, and the ablation in the toy setting. Confidence intervals are bootstrap or Student-t across runs, with a leave-one-step-out jackknife for the Hacker-Opus gaps.

## What they found

- The gradient-free statistic fails on its own terms. In an o3-lineage run the metagaming rate rises from near zero to 1.9% while the gap is usually negative or indistinguishable from zero; sneaky reward hacking rises overall from 11.9% to 20.7% but the uncentered correlation between interval gap and interval rate change is slightly negative; in a 24-step math run the rate of answers flagged as "lying" climbs from 7.3% to 16.0% by step 9 and back to 10.2% by step 24 while every step's gap is negative. In the Hacker-Opus run all seven tracked traits become more frequent, but only three have gap intervals entirely above zero.
- The decomposition tracks real runs. On the Olmo reward-hacking and CoT-unfaithfulness readouts across 237 updates from four continuations, predicted changes correlate with measured ones and the cumulative predictions approximately match the average cumulative rise; on the ~50B model, over 100 updates and five CoT traits, uncentered correlations of the full prediction range from 0.69 to 0.86, better than the gap baselines on the same traits.
- Against gradient-free baselines averaged over seven traits, the first-order prediction reaches r = 0.54, the strongest gap-based baseline 0.33, the covariance baseline 0.30, and the best-retroactively-chosen baseline per trait 0.36.
- The decomposition says *which* pressure did it, and the answer differs by trait: reward hacking and CoT unfaithfulness are attributed mainly to direct selection (partly offset by a negative within-class term, whose cancellation is policy versus KL); two off-task emergent-misalignment traits, never seen in any of the 9,600 coding rollouts, are attributed entirely to the within-class term.
- The causal test supports it in the toy setting: zeroing the selection term in the update suppresses metagaming while reward barely changes at one training environment, and slows reward learning noticeably at ten.
- Diversity prediction confirmed in the toy: with a positive gap engineered for every environment, metagaming still rises only unreliably at one training environment, and at three or more every sampled run reaches a nearly all-or-nothing outcome, with reward little changed at the end.

## Limits and open problems they name

The within-class term is mathematically defined but not interpretable: it bundles shared parameters, pooled-context/Simpson effects and rich-get-richer dynamics, and the authors say they cannot separate them. Traits must be classifiable, so the method is structurally blind to scheming that evades the classifier — they draw the explicit alignment moral that a mitigation built on this decomposition would suppress detection rather than the trait, and recommend it be used for understanding only. The attribution depends on the trait definition: with a broad misalignment rubric the measured increase and the decomposition both change. It is first-order only; the higher-order remainder is unestimated. Stepwise measurements are noisy enough that some reported cumulative agreements coexist with near-zero stepwise correlation. The diversity result rests on a toy whose token-marked behaviour was engineered to have exactly the four properties needed, and the authors say the notion of diversity there (a count of near-identical environments) will not transfer to real runs. Predicting final traits before a run is explicitly not achieved.

## What we take from it

Three things. **A measurement recipe**: to attribute a change in an output-level quantity to a specified cause, take the gradient of the quantity and the gradient of the update, and write the overlap as (correlation between the quantity and the objective) × (transfer of the update to the measurement set) — the transfer term is computed, not assumed, which is the part that a cheap correlation statistic omits and the reason the cheap statistic reversed sign in three separate runs. **A falsification discipline**: a predictor whose premise is "a positive correlation should cause a rise" should be shown to fail when the correlation is negative and the quantity still rises; here four independent runs supplied that evidence, and the paper reports them before the fix. **A warning already written into our own NOTES**: an attribution computed along an observed trajectory is not a causal statement about removing one of its terms — the authors say so explicitly of their own S/W split — and only the ablation, which they run in the toy but cannot run in the lived runs, licenses the causal reading.

## Tags

unit: whole-model
form: causal-abstraction
method: attribution
eval: prediction/simulation
goal: understanding; safety/auditing
