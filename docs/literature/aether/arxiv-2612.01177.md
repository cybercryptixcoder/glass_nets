# QWER: Quantized Weights and Errors in Reasoning at Three Bits

- **Key:** arxiv-2612.01177
- **Authors / organisation:** Minseok Shin; Horcrux Technologies, Seoul, Republic of Korea (single author; Claude named as a code and editing assistant)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.01177
- **Kind:** paper
- **Read from:** full text (v1 HTML build: abstract, S1-S8, Tables 1-3; Figures 1-3 via captions and restating prose; References as structure only)
- **Relevance to us:** 3 (central)

## What they wanted, and why

Quantizing a reasoning model below four bits is widely reported to do two things at once: lose accuracy and make the chains of thought longer. The author points out that these two stories imply different fixes. If the damage is mainly inflation, then controlling how eagerly the model commits to an answer, or how much it dithers, should recover the loss. If the damage is mainly wrong answers, no amount of length control will bring them back. This paper is a small, deliberately single-setting attempt to decide which effect dominates for one three-bit model, and then to repair it by changing the weights rather than the generation process. The goal is diagnostic honesty rather than a new state of the art, and the paper is written as a diagnosis with a negative result and a partial result attached.

## What they studied

A single model family: Qwen3-4B-Thinking, in its 2507 release. The full-precision reference runs in BF16 and the low-bit model is three-bit weight-only post-training quantization done with GPTQ, with one scale and zero point per group of 128 input channels. Evaluation is AIME 2025, 30 problems with four samples each, and a secondary diagnostic set is 320 OpenR1-Math problems solved once each. The unit of analysis is the **weight matrix of each linear layer and the error it produces**, read only through its downstream effect on token-level output distributions and on final answers. No neuron, head, direction or circuit is inspected.

## How they did it

First a paired diagnosis: the same 30 problems are solved by BF16 and by the three-bit model, answers are extracted only after the reasoning span ends and checked with a verifier, truncated outputs count as wrong, and all differences are reported as low-bit minus full-precision with a bootstrap interval resampling problems rather than samples. Second, a calibration experiment: windows of 2,048 tokens are drawn from traces the models themselves generate, and the quantizer is re-run with a Hessian in which each token's outer product is multiplied by a weight. That weight is one plus a scaled token-level KL divergence between the full-precision and first-quantized model's next-token distributions, plus a scaled Bernoulli divergence on the probability mass assigned to a fixed list of "commit" tokens (the opening of the answer span, the boxed token, end of sequence) and "hesitation" tokens ("Wait", "But"). Third, a pre-registered gate: the reweighted model is accepted only if it reduces divergence on held-out problems by at least five percent, on both BF16-generated and quantized-model-generated traces, with the interval's lower bound above zero. When the first design failed that gate, the author diagnosed the failure from the weight distribution and ran exactly one retry with the hesitation term switched off, comparing three variants on a development split and judging once on a separate test split with the acceptance rule fixed before seeing any variant result.

## What counts as an explanation here

A localisation claim of a specific kind: **which of two candidate mechanisms accounts for an observed behaviour**, decided by a matched paired comparison and by looking at where the loss is concentrated rather than at an average. The explanation is deliberately narrow and partial, the concentration of damage across problems is shown as a per-problem plot, and the repair attempt is explained by a measured property of the calibration weights (how concentrated their mass is). Nothing in the paper claims to predict, per input, which problems will fail; it claims only that in this setting the length story is not the one that fits the data.

## How they judged success

Accuracy on AIME 2025 against the full-precision model, mean generated tokens, truncation rate, tokens spent per correct answer, and token-level forward and reverse KL and the commit/hesitation Bernoulli divergence measured on held-out windows. Intervals are 95 percent percentile bootstraps, resampling problems for accuracy and windows for divergence. The controls that do the work are a **uniform-weight variant** holding the change in calibration data fixed while removing the measured weights, and a **capped-weight variant** that keeps the measured weights but truncates their tail at the 99th percentile. A pre-specified gate with a threshold and a direction was fixed before the retry variants were scored, with the development split selecting the variant and the test split deciding it.

## What they found

On AIME 2025 the three-bit model drops from 77.5 to 55.0 percent accuracy, a fall of 22.5 points with a 95 percent interval from minus 35.0 to minus 10.8. Mean output length moves from 20,653 to 21,300 tokens, a change of plus 648 with an interval from minus 1,128 to plus 2,473 that contains zero, and the truncation rate barely changes (18.3 to 16.7 percent); tokens per correct answer nonetheless rise by 45 percent, almost entirely because fewer problems are solved. The damage is concentrated: on six problems the full-precision model is right in all four samples while the quantized model is right in at most one, and on the easier 320-problem diagnostic set the quantized model is not inflated at all (53.4 against 51.9 percent solved, mean 9,119 against 9,865 tokens). The first weighting design failed its gate - KL fell by 6.0 percent only on traces produced by the quantized model, the very traces the weights were derived from, and the commit and hesitation terms moved in opposite directions - because 94.9 percent of the hesitation weight sat on the top one percent of tokens, giving the token weights an effective sample size of 2.7 percent. The retried KL-only variant reduced held-out divergence by 6.7 percent on full-precision traces and 7.3 percent on quantized traces with both lower bounds above zero, and its weight distribution widened to an effective sample size of 24.2 percent; mixing trace types with uniform weights instead did not reduce divergence at all (+0.2 and -1.8 percent). The author states plainly that a seven-percent divergence reduction is a necessary condition rather than evidence that accuracy is recovered.

## Limits and open problems they name

One model, one evaluation benchmark of 30 problems, and GPTQ as the only quantizer. Absolute numbers are not comparable to the earlier GPTQ work cited, whose protocol differs in model variant, sample count and full-precision reference. The gate metric was changed after the first result, and the retry's test split is not fully independent of the first holdout. Three-bit decoding speed was never measured, since accuracy was evaluated with fake-quantized weights. Divergence was measured on 2,048-token windows while the accuracy loss arises in generations up to 32,768 tokens, and the selected model was never evaluated on AIME 2025 at all. The causal role of weight concentration is supported by the data but not tested in isolation except through the retry.

## What we take from it

Three things, and none of them about how the model computes. (1) **A mechanism claim is decided by a paired comparison whose two arms differ in exactly one thing, reported with an interval that resamples the unit the claim is about** - problems here, not samples - and read on a concentration plot rather than on a mean, because a mean fall of 22.5 points can be six problems failing outright. (2) **A gate fixed before the data is seen, with a threshold, a direction and a required interval bound, is the cheapest protection against the analyst's own preference** - and when it fails, the honest move is to report the failure and its cause, not to widen the gate. (3) The warning we will carry: **a derived importance weight can concentrate on a handful of positions and make its own objective blind** - here the weighted Hessian that was supposed to repair the model was determined by the top one percent of tokens, and only the unweighted-rescaling control (uniform weights on mixed traces) distinguished the effect of the weights from the effect of the data. Method, measure and warning.

## Tags

unit: weights
form: description
method: weight-analysis, other
eval: downstream-task, ablation
goal: evaluation-of-methods, understanding
