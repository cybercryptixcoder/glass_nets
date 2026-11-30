# Sparse Transformer: a Controlled Testbed for Mechanistic Interpretability

- **Key:** arxiv-2610.19907
- **Authors / organisation:** Anton Korznikov, Alexey Dontsov, Elena Tutubalina
- **Date:** 2026-10-14
- **Link:** https://arxiv.org/abs/2610.19907
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

The authors argue that interpretability research is stalled less by a shortage of methods than by a shortage of units whose meaning is known in advance: an SAE dictionary or a circuit may be reconstructing something, but without a reference basis nobody can say whether the recovered pieces are the model's own computation or an artefact of the decomposition. Their proposal is to stop looking for the reference and instead train a model that has one. By making the MLP strictly activation-sparse they aim for a language model whose neurons can be inspected one at a time and whose MLP output is, by construction, a small sum of identifiable vectors. The larger goal is a testbed that sits between hand-built toy circuits and frontier models: real text, but a known unit set.

## What they studied

A five-layer decoder-only transformer, hidden size 256, eight heads, RoPE, untied embeddings, RMSNorm, trained on TinyStories. Each MLP has N = M x d_model neurons and keeps only the K largest ReLU activations per position before the output projection. The full grid is M in {1, 2, 4, 8, 16, 32, 64} crossed with K in {8, 16, 32, 64, none}, giving 35 models; the dense setting removes the gate. One model (M=32, K=8, roughly 8,192 neurons per layer) is the primary subject. Unit of analysis: the MLP neuron, used as a known feature basis; circuits are sets of neurons over all five layers, and the second study uses the neuron as a teacher-student mapping unit.

## How they did it

Training: 300,000 steps (about 4.9B tokens), AdamW, batch 64, cosine decay from 3e-4 to 1e-5, context 256, neuron resampling every 1,000 steps for neurons with activation frequency under 5e-6; all 35 models share a seed and data order, and checkpoints are released every 10 per cent of training. They fit a multiplicative power law relating validation loss to M and K, and check that the 35-entry loss matrix is nearly rank one. Interpretability is measured with an AutoInterp protocol: GPT-4o-mini writes a description from a neuron's top-activating contexts, then classifies 20 held-out examples from that description alone, for 100 randomly sampled neurons. Circuits are extracted by ranking neurons on their causal effect on the target token's probability and adding them by beam search, with two metrics computed at every circuit size (see the next section). Study one trains a TopK SAE and a TopK transcoder on layer 2's MLP output with dictionary size equal to the true width (8,192) and K equal to the true sparsity, then matches learned vectors to true neuron key and value vectors by nearest cosine. Study two distils layer 2's sparse MLP into a dense student with 1,024 neurons trained for 50,000 steps on the teacher's input-output pairs only, and maps teacher to student by conditional activation frequencies in both directions.

## What counts as an explanation here

Two forms, both designed to be partial but *checked*. First, the neuron dashboard: top-activating contexts at several intensity tiers plus a logit-lens projection of the neuron's input and output weights onto embedding and unembedding space, i.e. a short text description backed by evidence windows for one unit. Second, the neuron-level circuit: a set of MLP neurons whose zeroing out (of everything else) reproduces the next-token probability, presented as a short causal story with three functional groups. The paper's claim is not that either form is complete, but that on this model the thing being described is the thing doing the work, so an explanation can be scored against a reference rather than against behaviour alone.

## How they judged success

Faithfulness F = P_circuit / P_full (probability with all neurons outside the circuit zeroed, over the intact probability) and completeness C = P_ablated / P_full (probability with the circuit itself zeroed), with C lower-is-better and F allowed to exceed one when the excluded neurons are net-suppressive; both traced as neurons are added, with a 50-neuron budget, over 16 prompts. Controls: ablating 11 random neurons (C near 0.998 on the worked prompt); a dense model at matched loss and at matched width for AutoInterp; for study one, NMSE plus mean-max cosine similarity (for each true vector, the closest learned latent, averaged), across TopK with K of 8, 4 and 16, BatchTopK and Matryoshka, three seeds each, with dictionary size pinned to the true width so the true basis lies inside the hypothesis class; for study two, cumulative mass function asymmetry in both mapping directions against a random baseline, total-variation distance between student-space distributions stratified by pointwise mutual information, and cosine between each student weight vector and the teacher-distribution-weighted average of its teachers' weight vectors against a shuffled baseline.

## What they found

The power law fits the 35-model grid at R-squared 0.944, with a width exponent near -0.038 and a sparsity exponent near -0.015; the ratio implies width must grow roughly as the 0.4 power of K, so tightening from K=64 to K=8 costs about 2.3x width. Dead neurons stay negligible up to M=32 but reach 22.9 per cent at M=64, K=8 and 15.7 per cent at M=64, K=16; the primary model's dead rate is 3.5 per cent at a validation loss of 1.466. AutoInterp: 0.866 for the primary model, against 0.605 for the loss-matched dense model (M=4), 0.667 at matched width (M=32) and 0.565 for M=1 - so the gain tracks sparsity, not width. Twenty hand-built dashboards are each given a specific reading (planning verbs, a story's closing moral, loud sounds). Circuits: the worked prompt's 11-neuron circuit reaches F of about 0.956 and C of about 0.198, and clamping a hunger-state neuron's activation to five times negative drops the eating verbs while raising unrelated ones; across 16 prompts a median of 12 neurons reaches F of at least 0.95 in 15 of 16 cases, at a fixed budget of 20 neurons F averages 1.01 with a median C of 0.12, and 14 of 16 reach the F threshold while 11 of 16 reach C at or below 0.2. Study one: the transcoder's NMSE is 0.0094 against the SAE's 0.0358 (about 3.8x), its value-vector cosine is 0.709 against the SAE decoder's 0.464 and encoder's 0.410 (the headline 52.6 per cent is the decoder comparison), and its key-vector cosine is 0.564; the transcoder wins every metric in every alternative sparsity setting with value cosine at least 1.5x higher, for instance 0.661 against 0.378 at K=4. Study two: at the 80 per cent mass level each teacher neuron maps to about 20 student neurons while each student draws from about 150 teachers (consistent with the 8x compression); one student neuron is shown superposing four unrelated concepts; high-PMI teacher pairs sit closer in student space (mean TVD about 0.29) than anti-correlated pairs (about 0.44); and the weighted-average weight vector reaches cosine about 0.60 against a shuffled baseline of 0.15, for both keys and values.

## Limits and open problems they name

One dataset, five layers, hidden 256: features are surface syntax, character states and narrative conventions, and anything abstract, world-knowledge-like or long-range is out of reach at this scale - they propose scaling along the width-sparsity frontier. The authors also state the field-level limit that motivates the paper (no ground truth outside synthetic settings) rather than resolving it.

## What we take from it

A *method* and a *measure*, plus one warning. The method: if we want to grade a decomposition, we can grade it against a unit set that was forced to exist - good to know, but it only transfers to models we control. The measure is the reusable part. Mean-max cosine similarity against a known basis, printed alongside a reconstruction error, separates two failures that this folder's SAE entries usually conflate: a latent can reconstruct the output well and still not be the thing that produced it, and their SAE does exactly that in the regime where its hypothesis class contains the true dictionary. The warning is in appendix B: mean faithfulness saturates near 1.02 while mean completeness is still 0.20 at the same circuit size, and several prompts never reach a completeness threshold at all - a circuit that reproduces the model is not a circuit that is necessary, and on this model the two diverge at small sizes.

## Tags

unit: neuron | circuit
form: description | graph | dictionary
method: SAE | transcoder | ablation | patching | training-interpretable
eval: ablation | faithfulness | completeness | benchmark | prediction/simulation
goal: evaluation-of-methods | understanding
