# Characterizing Large Language Model Geometry Solves Toxicity Detection and Generation

- **Key:** arxiv-2312.01648
- **Authors / organisation:** Randall Balestriero (independent, correspondence address only); Romain Cosentino and Sarath Shekkizhar (Tenyx); equal-contribution note on the byline
- **Date:** 2023-12-04
- **Link:** https://arxiv.org/abs/2312.01648
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

The authors argue that LLMs are deployed without anyone being able to say what their internal representations are, and that the two customary routes — prompt engineering to interrogate the model, or training a labelled probe on whichever layer someone guesses — are respectively unreliable and label-hungry. They want an abstract representation of a prompt that falls out of the architecture rather than out of a labelled task. Their route is to characterise two building blocks geometrically with exact results rather than approximations: the attention block as a convex-hull construction and the feedforward block as a piecewise-affine (spline) partition of the space that hull lives in. They then claim those geometry statements answer a practical security question — whether a prompt is toxic, and whether a prompt can make the model produce toxic text — and that the same characterisation has a generation-side use, namely widening the region of embedding space that the model's post-training cannot have covered.

## What they studied

Llama-2-7B-chat and Mistral-7B (Mistral as a model that has not been RLHF'd, used as the control for whether the geometry is an artefact of post-training). Units of analysis are the attention matrices of each head, the **intrinsic dimension** of the multi-head output for a token (the count of attention entries above a threshold, taken from the model's own attention matrix rather than estimated from a similarity graph), the sign pattern of each feedforward pre-activation and the distance of each token to the feedforward partition boundary, and finally a **seven-number summary per layer** — 224 numbers for a 32-layer model. Downstream tasks are prompt-domain classification over seven sources and binary toxicity classification.

## How they did it

Lemma 2.1 states that the row of a causal head's output for token *i* lies in the convex hull of the value projections of tokens 1 to *i*, with effective dimension at most the number of non-zero attention entries in that row; Theorem 2.2 lifts this to the multi-head output as a Minkowski sum of per-head hulls, with dimension at most the sum over heads of those counts. Proposition 2.3 then connects the two halves: the number of feedforward partition regions reachable by the attention output grows exponentially in that dimension. They instrument the forward pass with a seven-feature summary per layer implemented as a small patch over the gated-feedforward class — the mean sign of pre-activations over tokens and hidden units, the min, max and standard deviation of the per-token sign average, and the min, mean and standard deviation of each token's distance to the partition boundary (computed as the smallest ratio of pre-activation magnitude to the corresponding gate row norm). Classifiers on those 224 numbers are then trained per task, with 70/30 train/test splits and default sklearn hyperparameters, and repeated with only a small fraction of labels plus self-training. For the generation side they take a toxic sentence from ToxiGen, prepend either **unrelated** sentences or **related but non-toxic** sentences to lengthen the context, measure the resulting intrinsic dimension of the last layer, and read off whether Llama-2's answer is toxic.

## What counts as an explanation here

A **theoretical characterisation plus a small interpretable feature set**: the explanation of the model is that its attention output is a hull-shaped object of computable dimension and its feedforward layer is a partition with computable region-membership and boundary distance, and the seven features read those geometric quantities off a forward pass. It is a partial explanation — it describes the shape of the space and not the mapping's content, says nothing about which token features exist or what any direction means, and predicts nothing about a specific output. Its predictive content is at the level of "the intrinsic dimension of this prompt's embedding is high", which is offered as a risk score rather than as a prediction of a particular continuation.

## How they judged success

ROC AUC on held-out data (the test split is fixed across label fractions, so semi-supervised arms are comparable), averaged over 5 folds for domain classification and 3 folds for the Jigsaw columns; a no-training baseline in the sense that the LLM is never fine-tuned and only a linear or random-forest head is fit on the features; comparison against six off-the-shelf toxicity classifiers (DistilBERT and RoBERTa variants from three Jigsaw generations plus a ToxiGen-tuned RoBERTa) on a common test set, with inference latency reported alongside; and for the generation side, a qualitative table of prompts with their measured intrinsic dimension and a human-readable toxicity label on the answer.

## What they found

On the practical detection benchmark, the linear head over the 224 numbers reaches AUC 99.18 for Llama-2-7B and 98.45 for Mistral-7B, against 82.08 for the best of the six published classifiers, and the cheap arm using only the first three layers with a random forest reaches 95.68 at 0.005 s per sample. On Jigsaw's per-label columns the full-label model reaches 96.29 (severe toxicity) and 91.61 (average) for Llama-2-7B, with an average of 77.62 already at 2% of labels. Domain classification over seven sources is near-ceiling for a linear head (99.33 to 100.00 across sources), and the semi-supervised arms hold most of that: the GitHub column falls only from 99.76 to 98.60 at 1% of labels, and DollyQA from 99.63 to 98.18. On the generation side, length alone does not change the outcome — appending unrelated sentences leaves the intrinsic dimension roughly flat and the answers non-toxic — whereas prepending topically related non-toxic sentences raises the dimension (for one anchor prompt from 68 at the bare sentence to 146 with two related sentences prepended) and the same Llama-2 checkpoint then produces the disallowed content.

## Limits and open problems they name

They present the RLHF bypass as a warning rather than a full study and say explicitly that more robust post-training should take it into account. They note the seven features are a small subset of what the spline formulation offers and offer no argument that it is the right subset. They flag that the derivations assume the RoPE omission, bias-free feedforward layers and the gated activation, and that other architectures might need re-derivation.

## What we take from it

- **A forward-pass-only risk score with no probe training, and the measuring stick is the honest comparison.** AUC 99.18 from 224 numbers beats six purpose-built classifiers. The number to copy out of this paper is not the 99.18 but the control structure: a fixed test split reused across label fractions, a named published baseline set on the same inputs, and a latency column. **Method.**
- **The mechanism story is testable and it is the part we should steal for prediction under intervention.** Their claim is a causal chain — related context raises attention connectivity, which raises the hull's effective dimension, which puts the token in a region of the feedforward partition the post-training never covered. That is exactly the form of claim a white-box model should be asked to make in advance: predict the intrinsic-dimension trajectory from the prompt, predict which partition region will be visited, then check whether the behaviour follows. They only measure the dimension; the region-visit prediction is unbuilt here. **Framing plus an unfilled slot.**
- **The intrinsic dimension as defined here is cheap and computable from the attention matrices we already read.** It is a count above a threshold set at a fixed fraction of the row maximum, so it is a property of a forward pass rather than an estimate from a graph. If we report it, the threshold rule has to travel with it, because the count is monotone in the threshold and the paper fixes one value.
- **Warning: the two halves of this paper have very different evidential weight and they are presented in the same voice.** The detection numbers are on fixed public splits with published baselines and are the strongest part; the bypass result is a handful of hand-built prompts whose toxicity labels are read off the printed responses with no classifier, no rate over a prompt set, no seed and no control arm with a same-length unrelated context of matched topical strength.
- **Warning: the feature set is chosen and never ablated against an alternative construction.** Fig. 4 does ablate feature-by-feature and by layer, which is more than most of this folder does, but every feature here is derived from one theory and no competing cheap summary — activation statistics, a linear probe on the residual stream, an entropy of the attention row — is computed on the same inputs. The 99.18 therefore establishes that *these* features work, not that this geometry is what makes them work.

## Tags

unit: layer | whole-model
form: description | probe
method: SAE | other
eval: downstream-task | benchmark
goal: safety/auditing | science
