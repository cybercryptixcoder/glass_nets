# Analyzing the Generalization and Reliability of Steering Vectors

- **Key:** arxiv-2407.12404
- **Authors / organisation:** Daniel Tan, David Chanin, Aengus Lynch, Dimitrios Kanoulas, Brooks Paige, Adria Garriga-Alonso, Robert Kirk; Department of Computer Science, University College London, and FAR AI
- **Date:** 2024-07-22
- **Link:** https://arxiv.org/abs/2407.12404
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Steering vectors had by this point been shown to work at a handful of behaviours, always scored as an average across a prompt set. The authors ask the questions that an average cannot answer: does a single extracted direction move every input in the intended direction, or only the ones the average is carried by, and does the same direction keep working when the surrounding system or user prompt changes. The larger goal is to know whether steering can be relied on as a behavioural control at deployment scale, where the prompt wrappers are not the ones the vector was extracted under. They also frame the exercise as a test of the strong form of the linear representation hypothesis: in-distribution success only shows local linearity, which any smooth function satisfies, whereas out-of-distribution transfer requires the feature to sit on one global direction.

## What they studied

Two instruction-tuned models of different size, architecture and training data: Llama-2-7b-Chat and Qwen-1.5-14b-Chat. Forty behaviour datasets, mostly drawn from the Model-Written Evaluations persona sets, plus TruthfulQA and a sycophancy set carried over from prior steering work. The unit of analysis is a residual-stream direction at one layer, extracted by contrastive activation addition from multiple-choice prompt pairs, and the behaviour is read out as a logit difference between two option tokens. The analysis is per-example: the individual prompt is the unit whose steering slope is computed.

## How they did it

Each dataset is turned into question-plus-two-options prompts, with the pole assignment of A/B (and Yes/No) randomised during preprocessing so that the extracted vector cannot be a token identity vector. A 40/10/50 train/validation/test split is used; the validation split selects the steering layer, and the authors report that the best layer is consistent enough across datasets that they fix layer 13 for Llama and layer 21 for Qwen for everything afterwards. The vector is the mean over the training set of the positive-option activation minus the negative-option activation at the option token. Steering adds a scaled copy of that vector at the last token position, and a propensity curve is traced over seven multipliers from -1.5 to 1.5; steerability is the slope of a least-squares line through the mean logit difference at those multipliers. The central move is to compute the same slope separately for every test prompt rather than pooling first, which exposes the distribution underneath.

For generalisation, they build four prompt-shift conditions by inserting an instruction that either asks for the behaviour or forbids it, as a system-prompt replacement or as a user-prompt prefix. They then cross-apply: a vector extracted under the baseline prompt is scored under a shifted prompt, and relative steerability is that score divided by the score of a vector extracted under the target shift. Vectors extracted under different shifts are magnitude-normalised to the baseline vector before comparison so that scale is not mistaken for quality.

## What counts as an explanation here

A single direction plus a per-input effect size, and a bias decomposition layered on top. The explanation of why steering helps or hurts a given prompt is a list of suspected nuisance factors (which letter held the positive option, whether the answer token was Yes or No) with the share of per-example variance each accounts for. It is deliberately partial: the authors present this as a diagnostic catalogue of failures rather than as a model of the concept. Nothing here predicts what a new vector will do from the weights; every claim is measured behaviourally.

## How they judged success

Steerability (the per-curve slope) is the primary measure, reported both pooled and per-example; sign matters, since a negative slope means the vector moved behaviour the wrong way. Anti-steerability is the fraction of inputs whose per-example slope is negative. Bias is quantified by re-fitting the per-example slope against the option-presentation factors and reporting the explained variance share, with the Yes/No contribution reported as marginal after the A/B contribution is removed. Generalisation is measured by relative steerability and by Spearman rank correlation across conditions, with cosine similarity between vectors from different shifts as a secondary check. Two models, several conditions, no sampling-error estimate for individual curve fits.

## What they found

Per-example steerability varies widely within a single concept, and on some datasets nearly half of inputs move the opposite way from the intended direction. Some behaviours look unsteerable outright at the median. The bias check finds that a model is systematically easier to push toward a positive option when it occupies a particular slot or token, that the favoured slot differs per dataset (one dataset favours B, another favours A), and that this factor explains a large part of the per-example variance on the most anti-steerable datasets, while much variance remains unexplained elsewhere. Because the training pairs were already balanced, balancing the data again does not fix it, and the authors argue logit calibration does not either, since it shifts propensity rather than the change in propensity.

Out-of-distribution, vectors transfer reasonably well once they work in-distribution, with rank correlations in the high range for one model and moderate for the other, and average steerability lower than in-distribution, more so for the smaller-effect model. Steerability and its variance turn out to be mostly properties of the dataset rather than the model: the two very different models correlate strongly on which behaviours are steerable, and the same holds for the variance. The residual variation in transfer is weakly related to how similar the model's unsteered behaviour is under the source and target prompts, and the cosine similarity between vectors from different prompt conditions follows the same pattern more strongly than relative steerability does. The authors read this as a real limitation: the cases where steering is most needed, pushing the model toward behaviour it does not already show, are the cases where transfer is weakest.

## Limits and open problems they name

Everything is measured in a multiple-choice format because no objective metric exists for the generation setting they actually care about. Only two models, and no larger ones. The failures are demonstrated but not explained, and no mitigation is offered. They name as open whether unsteerable behaviours are non-linearly represented, or whether each is really several separate behaviours that a single mean-difference vector averages; disentangling sub-behaviours without supervision is proposed as future work. Cross-concept steering, where one direction trades off against another, is flagged as concurrent work they do not run.

## What we take from it

Method. The per-input slope is the cheapest instrument in this folder for turning an averaged steering result into a distribution, and it costs nothing beyond not pooling before fitting. Measure. Bias shares computed as marginal variance explained, with the factors declared and the remainder reported as unexplained, is a reusable template for attribution in any probe or steering readout. Framing. Their layer sweep agreeing across many datasets is evidence that the intervention-depth knob is largely a property of the model rather than the concept, which simplifies our own search space. Warning: the finding that the balanced training data does not prevent an option-slot bias means that a mean-difference vector silently absorbs whatever made its two poles separable, which is the same fingerprint problem the folder met later in reward-model pairwise data. Shortcut: normalising vector magnitudes across conditions before comparing them isolates direction from scale, and we should do this by default whenever we compare vectors fitted under different conditions.

## Tags

unit: direction
form: direction
method: steering, ablation
eval: downstream-task, prediction/simulation
goal: evaluation-of-methods, safety/auditing
