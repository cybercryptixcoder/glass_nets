# Understanding (Un)Reliability of Steering Vectors in Language Models

- **Key:** arxiv-2505.22637
- **Authors / organisation:** Joschka Braun, Carsten Eickhoff, Seyed Ali Bahrainian (University of Tübingen); David Krueger (Mila, University of Montreal); Dmitrii Krasheninnikov (University of Cambridge)
- **Date:** 2025-05-28
- **Link:** https://arxiv.org/abs/2505.22637
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why
Contrastive activation addition works well on some behaviours and badly on others, and the earlier reliability study (Tan et al.) reported the split but not its cause. The authors ask two narrower questions: does the wording of the training prompt change the vector that comes out and the effect it has, and is the per-dataset reliability difference visible in the geometry of the training activations before any steering is tried. The motivating goal is to make steering selectable - to be able to tell in advance whether a behaviour is a candidate for a single linear direction at all. Their answer is that prompt choice matters less than the data's geometry, and that two cheap statistics computed on the extracted activations predict both how large the effect will be and what share of inputs will move the wrong way.

## What they studied
Llama2-7B-chat at one fixed layer (layer 13, following the earlier study), over the 36 multiple-choice behaviour datasets of Rogers et al. (1,000 prompt/answer triples each), split 250 training and 500 evaluation samples per dataset. The unit of analysis is a single residual-stream mean-difference direction per dataset plus the per-example activation differences it is built from, and the evaluation unit is the per-prompt change in the logit-difference propensity between the two answer options.

## How they did it
Vectors are built as the mean over training pairs of the difference between the activation recorded for the behaviour-matching answer token and the one recorded for the non-matching answer token, with the steering applied by adding a multiple of that vector to the residual stream at layer 13 during a plain-prompt forward pass. They vary the extraction prompt along three binary components - whether the answer token is already appended, whether an instruction encouraging or discouraging the behaviour is prepended, and whether five demonstration examples are included - giving seven prompt types, and they train one vector per dataset per type. Effect size is the mean shift in the logit difference between the matching and non-matching options, computed per evaluation prompt against the unsteered baseline; reliability is the fraction of evaluation prompts whose shift has the opposite sign, which they call anti-steerable. They then compute two dataset-level geometry statistics on the training activations alone: the mean cosine between each per-pair activation difference and the vector built from all of them, and a standard discriminability index between the positive and negative projected activation distributions along the difference-of-means line. Both are then set against the behaviour of the resulting vector across datasets.

## What counts as an explanation here
A geometric precondition, not a mechanism: the claim is that a mean-difference direction can only carry a behaviour if the per-pair activation differences agree with one another and if the two answer conditions are separated along the line joining their means. The explanation is a pair of scalar diagnostics computed from the extraction data, and it is intended as a selection test applied before committing to a steering vector rather than as a decomposition of the model.

## How they judged success
Steerability on the held-out prompts - mean signed shift in logit-difference propensity and the anti-steerable fraction - reported per dataset, then ranked; the predictors are the training-set mean cosine and the discriminability index, related to those outcomes across the 36 datasets. Prompt types are compared by dataset-wise mean shift and by pairwise cosine similarity between the resulting vectors. No random-direction arm, no shuffled-label arm and no statistical test with a confidence interval is reported; the evidence for every predictor is a scatter across datasets discussed in the text and shown in figures.

## What they found
All seven prompt types give a net positive average shift and none is clearly better than the others, but the vectors they produce disagree in direction - pairwise cosines across prompt types span 0.07 to 0.86, and even among the small family of prefilled variants the range is 0.61 to 0.86, so similar prompts do agree. Unreliability is the headline and it is large: roughly a third of all evaluation prompts are anti-steerable on average, 29% to 43% per prompt type, and the per-dataset range runs from 3% up to about 50%. For the six least steerable datasets the mean shift is negative for some prompt types. Datasets whose per-pair activation differences agree with their own mean difference steer well, and the disagreement in the worst group is described as dispersed or even orthogonal; the discriminability index tracks steerability in the same direction and also tracks the mean cosine. The authors' reading is that steerability is a property of the dataset, with prompt type a second-order factor.

## Limits and open problems they name
One model, one steering method, one layer, multiple-choice propensity only; the authors say non-multiple-choice data, other models and other steering methods (function vectors, preference-optimised vectors, and especially the matrix-valued methods) are untested, and they suspect the matrix methods may not fit. They also flag that any claim about which prompt type is best is sensitive to training-set size, because at 5-30 samples the within-type variance swamps the between-type differences while at 200-500 samples the resampling is redundant. The effect of this kind of steering on unrelated capability benchmarks is named as unmeasured. What they do not discuss is whether prompt type differences are caused by the position at which the activation is read, which they note is a different computation for prefilled versus generated answer tokens.

## What we take from it
A method and a measure. (1) The cheap pre-test: before trusting a fitted direction, print the mean cosine between the individual per-pair differences and the pooled direction, and the discriminability of the two conditions' activations projected on the same axis - both are computed from the extraction data alone and both are reported to predict the intervention outcome. (2) The reliability metric: effect size alone is not enough, and the anti-steerable fraction belongs beside every mean shift - this is now the folder's fourth independent arrival at that rule. (3) A warning about direction disagreement as a diagnostic: two vectors can produce the same behavioural effect and still sit at cosine 0.07, which means behavioural equivalence is not evidence that a direction identifies anything, and the disagreement between prompt types is itself a measurement of how much of the vector is extraction procedure. (4) A measure we can invert for prediction: the two diagnostics are functions of the training activations only, so they are candidates for a white-box model that predicts intervention outcome from a forward pass, but the paper shows only a cross-dataset scatter, never a per-input prediction - the per-example question is left open.

## Tags
unit: direction
form: direction
method: steering
eval: ablation | downstream-task
goal: understanding | control/editing | evaluation-of-methods
