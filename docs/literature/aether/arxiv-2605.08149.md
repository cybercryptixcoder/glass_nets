# Feature Rivalry in Sparse Autoencoder Representations: A Mechanistic Study of Uncertainty-Driven Feature Competition in LLMs

- **Key:** arxiv-2605.08149
- **Authors / organisation:** Harshavardhan (single author, Independent Researcher)
- **Date:** 2026-05-03 (v1; `<updated>` equals `<published>`)
- **Link:** https://arxiv.org/abs/2605.08149
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Feature dictionaries are normally read one latent at a time, and the authors think the informative
signal sits between latents: when a model is unsure, several concept representations are presumed to
light up together and suppress one another. They name that pattern feature rivalry - pairs of SAE
latents whose activations are negatively correlated - and set out to establish three things in
sequence: that rivalry is stronger when the model is uncertain, that it lies causally upstream of
the output, and that it can be used as a per-prompt correctness predictor. The larger goal is a
single-pass uncertainty signal that comes from the inside of the network rather than from resampling
its outputs, and is interpretable because it names which concepts are competing.

## What they studied

One instruction-tuned model, Gemma-2-2B-IT, in bfloat16, explained through Gemma Scope SAEs at
width 16k and a sparsity close to 71, loaded for thirteen layers (every second layer from 0 to 24).
Data is PopQA, a short-form factual question-answering set, held inside one dataset and split by the
model's own response entropy. The unit of analysis is the **latent pair** - two SAE features at one
layer whose activation vectors across prompts correlate negatively - and, in the second experiment,
the decoder-vector difference axis of such a pair.

## How they did it

Response entropy is measured per question by sampling twenty completions at temperature 1 and taking
the normalised Shannon entropy of first words; questions above 0.7 and below 0.5 become the
ambiguous and unambiguous conditions, 200 each, from a pool of 2,000. At each of the thirteen layers
the last-token hidden state is encoded, features with mean activation above 0.01 are kept and
subsampled to 300, and the layer's rivalry score is the fifth percentile of all pairwise Pearson
correlations of feature activations across prompts - so a more negative value means stronger
rivalry. Conditions are compared with Mann-Whitney U tests per layer. The second experiment takes
the twenty most rival pairs at layer 10, builds a "rivalry axis" as the normalised difference of the
two decoder columns, adds it to the last-token position during generation at multipliers 5, 10 and
20, and compares the rate at which the output changes against a stable random direction (the mean of
ten random unit vectors). The third experiment scores each of the 400 prompts individually: the
fifty most active features at layer 10, the fifth percentile of pairwise cosine similarity between
their decoder vectors, then a ROC comparison of that score against softmax confidence for predicting
whether the ground-truth answer appears in the output.

## What counts as an explanation here

A population-level statistic over a dictionary: a pair of latents and the sign of their correlation
is the object, and a low fifth-percentile correlation at a layer is the claim that the layer is in
competition. It is partial in the dictionary sense - the score is computed over 300 subsampled
features, so no claim is made that a specific pair *is* a concept - and it is predictive at the
prompt level only (a correctness AUROC, not a mechanism). The steering experiment is the only part
that makes a causal claim, and it makes it about the decoder-difference axis, not about the pair.

## How they judged success

Three tests in sequence. Localisation: Mann-Whitney U on the correlation distributions per layer,
with the family-wise correction described as implicit in testing thirteen layers. Causality: flip
rate of the generated output under rivalry-axis steering against a matched random-direction
baseline, counted in how many of the twenty pairs show the advantage, at three multipliers.
Prediction: AUROC and calibration curves for correctness, with softmax confidence as the comparison
signal and chance as the floor. There is no second model, no second dataset, no seed replication and
no interval on any of the three numbers.

## What they found

Rivalry is stronger for high-entropy questions at **layer 0** (p = 5.3 x 10^-26) and **layer 12**
(p = 5.8 x 10^-5), and at no other tested layer once the thirteen-layer correction is applied, and it
weakens with depth overall. Steering along the rivalry axis beats the random direction in 15 of the
20 pairs at multiplier 5, with mean flip rates of 0.20 against 0.14 (a gap of +0.06) and a best pair
gap of +0.16; at multiplier 10 the advantage holds in 14 of 20, and at multiplier 20 it disappears.
The per-prompt rivalry score reaches AUROC 0.689 for answer correctness against 0.808 for softmax
confidence; both are above 0.5 and both calibration curves are monotone. An appendix plot of flip-rate
gap against correlation strength shows no monotone relation, so the most negatively correlated pairs
are not the most causally potent.

## Limits and open problems they name

One model, one dataset, 200 prompts per condition. The per-prompt score is a proxy and the authors
say so: fifth-percentile cosine similarity between decoder vectors of a prompt's active features is
not the cross-prompt activation correlation of Experiment 1, because a single prompt gives no
distribution to correlate. Layer 10 is chosen for both the steering and the per-prompt score because
it maximises the *difference* between conditions, while the statistically significant layers are 0
and 12 - the experiments that carry the causal and predictive claims therefore sit at a layer the
localisation test did not single out, and the paper does not discuss that. The causal effect is
described by the authors themselves as modest, and they read it as rivalry being part of a
distributed computation rather than a gate. The relation between rivalry strength and causal potency
is left unexplained. Multi-model replication, other task shapes and whether reducing rivalry improves
calibration are named as future work.

## What we take from it

- **The first entry in the folder that signs a pair interaction at the feature level and verifies
  the sign biologically - and the sign is negative (competition), which is the case runs 1099 and
  1100 predicted as possible and never observed as a negative; the *constructive* case was run 1100's.** Runs 1097, 1098
  and 1104 all scored pairs and none could say whether a pair composes or competes; this paper's
  quantity *is* the negative tail of the correlation distribution and its companion intervention is
  a difference of the two decoder columns. Method to reuse: a pair statistic that is a **tail
  percentile of the correlation distribution**, with its strength, its count of significant layers
  and its causal potency reported as three separate numbers - an appendix plot here shows the three
  do not move together.
- **Warning, and the cheapest artefact test in the folder: a score defined over active features can
  satisfy its intended claim by definition.** Experiment 3 restricts to the fifty most active
  features and takes the fifth percentile of pairwise **cosine** similarity between decoder columns.
  Every SAE decoder is trained to be expansive in its top-activating directions, so a low tail of
  decoder cosines among the most active features is expected whether or not the model is uncertain.
  The entry's numbers must be read as "within the most active subspace, some pairs point apart",
  which is a property of the dictionary, not evidence of competition - and before we import any such
  score we compute it on features drawn at random from the same dictionary and on prompts with
  known-easy answers. **This is the null that would have separated the two readings and it is not
  run.**
- **Rule: an intervention is a control against its own statistic only if the matched baseline is a
  fitted matched baseline.** The random baseline here is the normalised mean of ten random unit
  vectors; that controls steering *magnitude* and nothing else. A better control, available without
  new measurement, is a difference of two decoder columns from a pair matched on correlation but
  drawn from a non-significant layer - a +0.06 flip-rate gap on a random baseline does not tell us
  whether the chosen layer mattered.
- **Rule: a reported significance that survives a correction implied rather than applied is flagged
  when we quote it, and every significance we publish states its test family explicitly.** The layer
  0 and layer 12 p-values are described as surviving "the Bonferroni correction implicit in testing
  13 layers"; the test at layer 0 is on hidden-space correlations of the *initial encoding*, which
  is the layer where the dictionary is least likely to be causally involved and most likely to
  inherit structure from token embeddings.
- **Short version of what it gives us:** the negative sign exists and the folder can now write the
  signed companion to every magnitude score it already holds, but this paper's own effect is small,
  its predictive score is beaten by softmax confidence, and its central novelty (rivalry) rests on a
  statistic that a dictionary's training objective produces by construction. Cite it as the naming
  and the first negative sign; do not cite its AUROC or its flip rates as effect sizes.

## Tags

unit: feature
form: dictionary | steering
method: SAE | probing | steering
eval: ablation | prediction/simulation | downstream-task
goal: understanding | evaluation-of-methods
