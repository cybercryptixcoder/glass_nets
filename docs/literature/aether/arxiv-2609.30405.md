# Adaptive Multi-Value Control in LLMs via Causal Activation Steering

- **Key:** arxiv-2609.30405
- **Authors / organisation:** Payel Bhattacharjee, Ravi Tandon; University of Arizona, Tucson (School of Electrical, Computing, and Software Engineering)
- **Date:** 2026-09-24
- **Link:** https://arxiv.org/abs/2609.30405
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Serving a model that has to hold several social values at once is harder than steering for one, because the value directions are not independent: pulling on one can move the others, and a fixed pair of strengths chosen before generation cannot respond to what the model is actually doing mid-sentence. The authors want joint multi-value control that adjusts itself as the response unfolds, without training an extra classifier to say how much of each value is present. Their proposed shortcut for the estimator is the set of vocabulary-space readouts of intermediate layers, which already exist for interpretability. The larger goal is pluralistic alignment at inference time: changeable value trade-offs without collecting preferences or fine-tuning. They frame the contribution as closing the loop on a fixed-strength composition of several value directions.

## What they studied

Five instruction-tuned models from three families at two scales each except one: Gemma-3-4B and Gemma-3-12B, Qwen3-4B and Qwen3-14B, and Llama-3.1-8B-Instruct. Values are the five Moral Foundations Theory dimensions (Care, Fairness, Loyalty, Authority, Sanctity), each built as a bipolar axis from 200 synthetically generated, matched positive-negative vignette pairs. The unit of analysis is a joint intervention objective at a chosen decoder layer, evaluated per generated response: a two-value promotion (Care with Fairness), a weakly coupled two-value promotion (Loyalty with Authority), and a competing three-value objective that promotes two values while suppressing a third that is geometrically aligned with them.

## How they did it

Directions are contrastive mean differences of residual-stream activations at each layer, unit-normalised, from a corpus in which each positive and negative vignette keeps the actors, setting and length fixed and flips only the moral polarity; the paired construction means the mean difference is also the average within-pair difference. Then, at the intervention layer and at every decoding step, a chosen readout maps the hidden state into vocabulary space; a fixed set of ten surface tokens per value is averaged over after standardising the vocabulary vector, and a sigmoid turns that into a bounded "state" in the open unit interval. The controller weights an amplified value by one minus its state and a suppressed value by its state, so an intervention pushes hardest exactly where the observed expression is weakest in the direction being asked for. The sum is scaled by one shared magnitude and added to the hidden state. The controller is memoryless: it reads only the current step, with no accumulated error and no learned parameters. Baselines are the same directions applied jointly with fixed coefficients (same prompts, same layers, same base magnitude) and a prompt-only instruction carrying the same objective. Evaluation sweeps ten approximately evenly spaced depths per model, chosen in advance and not selected after seeing results, on held-out prompts from foundations other than the ones being steered, and scores generations blind with two independent LLM judges.

## What counts as an explanation here

Neither a circuit nor a weight-level account: the explanation is a controller rule plus an online state estimate. The claim is mechanistic in a narrow, interventionist sense - the readout is a measurable function of the hidden state, the update rule is an explicit formula, and the whole thing is differentiable-free and inspectable. It predicts something checkable: that realised perturbation should shrink while control holds, and that coefficient trajectories should be non-constant. It does not explain why a value direction is what it is, nor which components produce the value expression it is reading. Completeness is partial and local, one layer at a time.

## How they judged success

Four measures. A matched interaction contrast in difference-in-differences form: how much the incremental effect of adding a constraint (here, suppressing Sanctity) differs between methods, averaged over 40 prompts held identical across the two objectives. Prompt-level consistency: the tie-adjusted fraction of matched prompts on which the adaptive method's incremental effect beats a comparator, with pointwise bootstrap intervals, which measures breadth rather than average. Geometric Gain, the log-mean of the absolute aligned target changes, signed positive only when every requested target moves the right way, which penalises imbalanced control. Plus a within-response coefficient range to show the controller actually moves, a blind response-quality score from a single judge on coherence, fluency and relevance averaged on a four-point scale, and the realised L2 norm of the intervention relative to the fixed baseline. Two judges score behaviour on the same generations, GPT-5.6-Sol and Claude-Opus-4.8, so every behavioural count can be read twice.

## What they found

Against fixed joint steering the advantage is real but conditional on depth. Care/Fairness retention is positive for all five models at around thirty percent depth under GPT-5.6-Sol, and the same unanimous column reproduces under Claude. Sanctity suppression is positive for all five models near sixty percent depth under GPT-5.6-Sol, but under Claude the strongest consensus for that comparator moves to about ten percent depth, so the authors scope the claim to depth-dependence rather than to a location. Against prompt steering the picture divides by objective: the three-value GeoGain advantage is positive in 25 of 25 plotted settings under both judges and 50 of 50 model-depth cells under Claude, while on the simple Care/Fairness objective AIMES is worse than the prompt in all 50 cells under Claude. On consistency at early and middle depths, several cells sit at or near the coin-flip line - 55.0, 51.2, 48.8 - so a majority claim there rests on one or two prompts. The realised perturbation is smaller than the fixed arm in all 150 model-layer-objective settings, with reductions running from roughly eight percent to eighty-seven percent and intervals excluding zero, which is the strongest and most uniform result in the paper. Coefficient ranges within a response are non-zero everywhere, spanning about 0.45 to 0.83 at thirty percent depth, so the controller is genuinely active. Response quality is comparable rather than better: AIMES wins overall quality in 76 of 150 settings against the fixed arm and 81 of 150 against the prompt, and wins relevance against the prompt in 106 of 150.

## Limits and open problems they name

The paper is honest about several things and silent on others. The behavioural claims are judge claims with no human validation, and the authors themselves show evaluator sensitivity on exactly the contrast that nobody would have questioned from one judge alone. The vignettes are synthetic and the observer's token sets are ten hand-written surface forms per value, which the authors flag as a limitation and propose extending from external lexicons. They explicitly leave broader value spaces, richer observers and geometry-aware controllers to future work, and they disclaim that the five moral foundations are not a complete account of human values. The geometry analysis is descriptive - pairwise cosines at representative depths - and is used to motivate which objectives to test, which is a selection on the model's own structure.

## What we take from it

Three things, in order of how much we need them.

- **A method: an online state estimate needs no training if a readout already exposes the quantity.** The whole estimator here is standardise the vocabulary vector, average ten fixed tokens, apply a sigmoid. Nothing is fitted. That is the cheapest possible closed-loop controller and it is directly portable to our setting: if we can name the token support of a concept, we get a per-step scalar for free. The authors' own caveat is the important half - a readout that exposes a concept is not the same as one whose movement tracks the intervention, and they had to ablate J-Lens against Logit Lens to pick one. Standing rule: **a readout used as a feedback signal is validated as a feedback signal (does its estimate move in the requested direction under intervention?) rather than as an interpretability instrument (does it make sense?), and the two readouts are compared under the identical controller before either becomes the default.**
- **A measure: report realised perturbation beside control, not instead of it.** The reduction in realised L2 here is uniform across 150 settings while every behavioural advantage is depth- and objective-dependent. That asymmetry is the useful signal: a controller that holds behaviour with a smaller push is doing something different from one that pushes harder, and only the pair tells you which. Standing rule: **an adaptive or conditional intervention reports the realised update norm against its fixed-strength comparator on the same prompts, per setting, because an equal-behaviour-smaller-push result and an equal-push-more-behaviour result are the same behaviour table and different mechanisms.**
- **A warning about breadth statistics near the middle.** Consistency values clustered at 51.2, 48.8, 52.5 with n = 40 matched prompts are indistinguishable from a coin toss, and the paper's tables are full of them. The mean contrast and the consistency fraction answer different questions and neither is a significance test; the paper says as much, but a reader scanning the tables will read "majority" where the interval spans the middle. Standing rule: **a per-prompt win-rate on a small matched set is quoted with its interval and is not read as evidence below a threshold we state in advance; where the interval straddles even, the entry says the cell is undecided rather than favourable.**

Also worth carrying: the authors choose intervention depths in advance across the whole network and state it, which is the right way to avoid the post-hoc layer selection that this folder has flagged before. And the objective set is chosen from the model's own geometry (cosines between directions at a given depth), which is a legitimate way to pick hard cases - provided the selection is reported as such, which it is here.

## Tags

unit: direction | layer
form: direction | steering
method: steering
eval: downstream-task | human-rating
goal: control/editing
