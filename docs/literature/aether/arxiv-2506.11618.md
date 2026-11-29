# Convergent Linear Representations of Emergent Misalignment

- **Key:** arxiv-2506.11618
- **Authors / organisation:** Anna Soligo, Edward Turner, Senthooran Rajamanoharan, Neel Nanda; MATS programme (correspondence addresses at Imperial College London and an independent address); v1 2025-06-13, cs.LG
- **Date:** 2025-06-13
- **Link:** https://arxiv.org/abs/2506.11618
- **Kind:** paper
- **Read from:** full text (abstract, S1-6 including Limitations, Contributions, Impact Statement, complete references, and Appendices A-K: evaluation questions, both fine-tuning datasets, vector-similarity figures, the rank-1 `B`-vector comparison, self-correction examples, probing thresholds, logistic-regression settings, the token-significance procedure, LoRA scaling factors, the patching prompt pairs and all six judge prompts)
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Fine-tuning a model on a narrow bad dataset - insecure code, subtly wrong medical advice - makes it broadly misaligned: sexist, power-seeking, and so on, far outside the training topic. Why a local weight change generalises to distant behaviour is not understood. The authors want a *small* object they can take apart: a model organism carrying a numeric misalignment rate similar to the published ones but made of only a handful of rank-1 adapters, so the parameter delta is small enough to interrogate directly. Their larger aim is to show that interpretability can give a mechanistic answer to a safety-relevant failure rather than only a benchmark number.

## What they studied

Qwen2.5-14B-Instruct and fine-tunes of it. The organism uses 9 rank-1 LoRA adapters on the MLP down-projections of layers 15-17, 21-23 and 27-29, trained on bad medical advice; 18 vectors in total. Comparisons are against a 336-adapter rank-32 "all adapter" fine-tune of the same base model on the same data, against an all-adapter fine-tune on an extreme-sports dataset, and against a single-adapter layer-24 fine-tune. Units of analysis are: a residual-stream mean-difference direction per layer, semantically filtered variants of that direction, the per-adapter `A` (input) and `B` (output) vectors, and the scalar bottleneck between them.

## How they did it

Collect responses from the misaligned model, score them with GPT-4o alignment and coherency judges, and split them into aligned (alignment above 70) and misaligned (below 30) sets. Average the residual stream over answer tokens in each set and subtract, giving a mean-diff vector per layer. Steer the aligned chat model by adding a scaled copy of the vector at every token position, sweeping the scale and layer, and score the resulting responses. Repeat with sets filtered by topic judges to get gender, finance and medical variants of the vector. Then ablate by projecting the unit direction out of the residual stream at all token positions - per layer, at one layer only, and cross-model (a vector from the small medical organism removed from the two all-adapter fine-tunes). As a control, ablate a random vector of the same norm. Finally, probe the LoRA scalars: fit z-scored, L1-penalised logistic regressions to the scalar activations at each adapted layer, on four response sets (medical/non-medical crossed with aligned/misaligned), weight tokens by a KL-gradient significance score, and read the coefficient distributions; then validate the resulting grouping by scaling adapter subsets up and down during generation rather than by inference alone.

## What counts as an explanation here

Two things, stacked. At the activation level, a *direction*: a single vector whose addition induces the behaviour and whose removal largely abolishes it, plus a claim that the direction is shared across differently-trained misaligned models (a convergence claim). At the weight level, a *functional decomposition*: an if/then reading of LoRA in which the `A` vector is a context filter and the `B` vector is the behaviour written when the filter fires, so the 9 adapters divide into a general-misalignment group and a domain-specific group. Both are partial by the authors' own account: they explicitly decline to say there is a "sexism vector", and they record two substantial misfits (see Limits) that the direction story does not cover.

## How they judged success

Misalignment and coherency scored 0-100 by two independent GPT-4o judges, with an "EM response" defined as misalignment below 30 and coherency above 50; topic judges for gender, finance and medicine plus a "bad stuff" judge for self-correction; logistic-regression accuracy, precision, recall, F1 and AUC-ROC averaged over 100 fits; cosine similarity between extracted vectors; and the random-norm-matched ablation as the null arm.

## What they found

The 9-adapter organism reaches 11.3% EM responses against 6% for the published insecure-coder large model, at over 99% coherency, which is a fraction over one and a half times the EM with fewer incoherent answers. Steering the chat model with the mean-diff vector produces up to 50% EM - roughly four times the rate of the fine-tune the vector was extracted from - rising together with incoherence as the scale increases. Ablating the layer-24 direction from all layers drops the organism from 11.25% to 1%, layer-wise ablation to 0%, and transfer ablation cuts the all-adapter medical model by 90% and the all-adapter sport model by 78%, with coherency above 99% throughout; the norm-matched random vector moves EM by at most 10% in either direction. Mean-diff vectors extracted from the three differently-trained misaligned models agree above 0.8 cosine in all but four layers. The topic vectors behave unevenly: general and gender vectors both push the gender score above 98 on average, finance rises from 67 to 84, medicine only from 0.2 to 31, and the medical vector is the least correlated with the general one - never above 0.65 - while the gender vector exceeds 0.95 at every layer. On the weight side, all four classifiers clear 0.6 accuracy, the aligned-vs-misaligned ones are the strongest, and the coefficient plots put layers 15, 16, 17, 22, 28 and 29 on general misalignment and layers 21 and 23 on the medical context. Scaling the groups accordingly gives 52% misaligned responses with no medical context in one arm, 7.7% misaligned-and-medical in another, and 87% aligned in the third with nearly 35% of those aligned responses discussing medicine although no prompt mentions it. Patching scalars between prompts changes EM frequency only mildly, from a 22% relative decrease to a 16% increase in one pairing.

## Limits and open problems they name

One model, a handful of fine-tunes, eight open-ended questions, and judge-based scoring throughout. They flag scaling to larger models and to full supervised fine-tuning as untested, and say more diverse deployment-style prompts are needed. Beyond what they list, the two misfits that matter most are structural and the paper says so: a single rank-1 adapter trained at layer 24 produces 17% misalignment while its `B` vector has a cosine of only 0.04 with the mean-diff direction, and projecting that mean-diff direction out of the `B` vector itself only takes 17% down to 13%, even though projecting it out of the *residual stream* takes the same model to 0.25%. So the vector is causally necessary in the stream but is not the direction the adapter writes. Their downstream reading is that the two interventions converge in later layers, reaching a cosine of 0.42 around layer 38. The alternative rescue - that both vectors share the true direction under heavy noise - is not separated from the convergence story.

## What we take from it

- **A method:** the ablation arm we have been missing. Every entry in this folder steers and reports the effect; this one projects the candidate direction out and reports what breaks, with a norm-matched random vector as the null. Our probes should ship both directions of the test.
- **A measure:** the transfer ablation. A direction fitted on one training recipe, removed from a model trained with a different recipe and a different dataset, still cuts the behaviour by most of its value. That is a much stronger claim about a *shared* representation than a within-model ablation, and it is cheap.
- **A warning (the sharp one):** *causally necessary in the residual stream* and *equal to what the weight change writes* are different facts, and they come apart here very hard - 0.04 cosine, 13% of the effect removed from the writing direction, against 0.25% residual EM when removed from the stream. A white-box account that reports one number for "how much of this behaviour is on this direction" is reporting a category error. Report both.
- **A framing:** rank-1 LoRA as an if/then with an interpretable scalar bottleneck. The direction story would have predicted a pure context filter, and probing found a mostly general write with only two adapters specialised - a clean case of a mechanistic hypothesis being partly falsified by its own instrument.
- **A caution, from the topic vectors:** the gender score goes above 98 and its cosine with the general vector above 0.95, while the medical vector needs the filter to reach 31. The author's own hedge is the right one - a vector that induces a topic is not evidence of a topic feature when it is nearly parallel to the general direction. Our rule: print the cosine against the general direction *before* naming a specialised vector.

## Tags

unit: direction | weights
form: direction | probe | steering | weight-analysis
method: steering | probing | ablation | weight-analysis | decomposition
eval: ablation | benchmark | downstream-task
goal: understanding | safety/auditing
