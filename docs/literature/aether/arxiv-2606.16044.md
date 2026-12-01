# Circuit Tracing in Autoregressive Protein Language Models

- **Key:** arxiv-2606.16044
- **Authors / organisation:** Darin Tsui, William Deinzer, Daniel Saeedi, Amirali Aghazadeh; School of Electrical and Computer Engineering, Georgia Institute of Technology
- **Date:** 2026-06-14
- **Link:** https://arxiv.org/abs/2606.16044
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why
Generative protein language models make sequences nobody has seen, but nobody can say which internal steps produce a given residue. Interpretability in this field had mostly been applied to representation models (masked encoders), where the task is scoring, not generation, so existing sparse-feature work stopped short of the computation that actually writes a sequence. The authors want a replacement model for an autoregressive, mixture-of-experts protein generator that (a) reproduces its output distribution well enough to stand in for it, and (b) comes with named units that can be grouped into small circuits and checked against known biochemistry. The larger goal is the one this survey cares about: a surrogate that is both faithful and readable, where faithfulness is a number and readability is a biological claim.

## What they studied
ProGen3 at 112M parameters, a sparse mixture-of-experts generative protein model trained on both causal generation and span infilling (10 layers, 384-dimensional residual stream). The unit of analysis is a *cross-layer transcoder latent*: a sparse feature that reconstructs a layer's MoE output from latents at all earlier layers, so units are features indexed by (layer, latent). One scoreboard unit is a *circuit* - a few hundred latents elected by attribution - and one evaluation unit is a generated protein or a mutant scored for fitness. They also train a per-layer transcoder with identical hyperparameters as the baseline.

## How they did it
They train the cross-layer transcoder on five million UniRef50 sequences up to 1022 residues, using the generator's own 2:1 causal-to-infilling mix and a sampled mixture of mask lengths, and treat the whole mixture-of-experts block as one input-output map rather than modelling the routing. Reconstruction is mean-squared error between each layer's MoE output and a sum of decodings from all earlier layers, plus an auxiliary loss that keeps dead latents alive. To make a "replacement model" they swap the MoE outputs for transcoder reconstructions while keeping the real attention heads, because full recursion compounds reconstruction error. Circuits are then found by a greedy gradient-attribution loop: score every latent by the magnitude of activation times gradient of KL divergence between the replacement model and the original, add latents in batches of 32, and stop at a budget (1.2x the full-transcoder KL for generation, 70% of the original Spearman for fitness, capped at 1000 latents). Generation is measured by re-scoring generated sequences with the original model's negative log-likelihood, on 1000 Swiss-Prot sequences at 30% identity, with low-complexity output filtered. Fitness is measured as Spearman correlation against eight ProteinGym deep-mutational-scanning assays, 256 balanced train mutants and 1000 test mutants per fold over five folds. Circuits are rendered as graphs with virtual-weight edges (activation times Jacobian through frozen attention) and read against Swiss-Prot top activations projected onto structure.

## What counts as an explanation here
A two-part artifact: a **sparse replacement model** (a transcoder whose latents can be substituted for the real MoE layers, i.e. a surrogate) plus a **circuit** - a small set of latents and weighted edges between them - that is meant to carry the behaviour. The explanation is deliberately partial and it does predict: the replacement model produces logits, so the claim "these 719 latents reproduce this distribution to within the stated tolerance" is testable. The biological reading (this latent is a catalytic-loop detector) is a separate, human-authored layer on top, added by looking at top-activating sequences and structure projections.

## How they judged success
Three measures, all with a same-hyperparameter per-layer baseline: (1) negative log-likelihood of generated sequences under the *original* model, converted to a percentage of the original model's likelihood that the replacement recovers; (2) Spearman correlation between predicted and measured fitness on held-out mutants, reported as a fraction of the original model's correlation recovered; (3) circuit size in latents, as a compression figure. Replacement-model ablations are on the tables too - direct (ground-truth residual stream at every layer, an upper bound available only to the cross-layer architecture), sequential (ground-truth attention), and full replacement (both sublayers reconstructed). The biological claims are qualitative: named motifs, positions, and direction of change for two hand-picked cases.

## What they found
Causal generation: all latents give 2.50 NLL against the original's 2.00 (about 60% likelihood recovered), against 2.57 for the per-layer baseline; circuits of 719 latents on average (under 2% of the latent space) reach 2.54, versus 2.59 per-layer. Fitness: all latents reach 0.28 Spearman against the original's 0.29 (about 95%), per-layer baseline 0.25; circuits of 256 latents (0.6% of latent space) reach 0.23 (80%). Infilling: everything lands near the original's 2.91 (2.89 and 2.87 for the two transcoders), which the authors explain by the 112M model being weak at infilling rather than by the transcoder being good; their own confidence that this result means anything is low and they defer it to larger checkpoints. Direct replacement is consistently best and full replacement worst, matching the error-compounding expectation. Latent density in circuits is U-shaped: concentrated in the first and last layers, sparse in the middle. Qualitatively, a kinase circuit routes single-residue detectors in layer 1-2 into a catalytic-loop detector in layer 5, a motif-narrowing latent in layer 7 that appears in two different motif circuits, and a final-residue detector in layer 8; a GRB2 fitness circuit puts a hydrophobic-core latent whose attribution rises by more than half for a known beneficial mutation and a binding-site latent whose attribution falls by about that much for a known deleterious one. Steering failed: steered sequences were indistinguishable from unsteered ones in likelihood, and all outputs were riddled with low-complexity runs.

## Limits and open problems they name
1. **The replacement only reaches 60% of the likelihood.** The gap between 2.50 and 2.00 is not closed, so a large part of the generator is not in the surrogate; fidelity is reported as a fraction recovered, not as equivalence.
2. **Attention is held fixed.** The main-text results keep real attention heads, so the circuits explain the MoE half of the model and say nothing about the attention pathways; full recursion degrades badly and they did not fix it.
3. **Mixture-of-experts routing is abstracted away** - the transcoder models the whole MoE block as one map, so per-expert computation is invisible; expert-specific latents or crosscoders are named as future work.
4. **Annotation is manual and bounded by known biology.** They picked kinase and GRB2 because the literature is rich enough to check against, which means the qualitative half is confirmation on favourable cases, and mechanisms not yet in databases could not be validated.
5. **Scoring and generation disagree.** The model's likelihood ranks mutants sensibly but it cannot generate sequences in that fitness distribution, and steering produced nothing better than baseline; they suggest this gap is a capability limit of the 112M checkpoint but leave it unresolved.
6. **Cost scales quadratically**: decoder matrices grow with the square of depth, and the transcoder is already about 115M parameters for a 112M model.

## What we take from it
- **Method (usable now):** the direct/sequential/full ladder is a clean way to price *where* faithfulness is lost in a surrogate. Direct replacement is an upper bound on representational fidelity because it never propagates its own error; sequential adds the stream; full replacement adds attention. Quote the rung as part of the number, because the same architecture scores very differently across them, and never compare two surrogate architectures at different rungs.
- **Measure:** reporting "fraction of the original's likelihood recovered" makes a surrogate's shortfall legible instead of hiding it behind a KL. Pairing that with circuit size gives the compression-versus-fidelity curve for free.
- **Framing:** a circuit defined by an *attribution budget* (keep adding latents until the circuit's mean KL is within a fixed multiple of the full transcoder's KL) is a defensible, reproducible object, and the latents that reappear across tasks are the interesting part - one layer-7 latent sits in both kinase motif circuits. Shared latents across tasks are a cheap internal-consistency test.
- **Warning:** the fixed-attention caveat is the big one. When a surrogate only covers one sublayer class, the resulting graph is a graph of that class; calling it "the circuit for generation" overstates it. Our write-up should state which components are real, which are reconstructed, and which are absent.
- **Warning:** the U-shaped latent density (dense at the ends, sparse in the middle) is a structural prior that any per-layer read should expect, and it also means a flat "importance by layer" plot needs the circuit-size normalization to be interpretable.
- **Warning:** success on the scoring task did not transfer to the editing task. Reading a circuit correctly does not entail being able to steer with it, and a steering null is not evidence the circuit is wrong - here the authors pin the failure on the base model, but they cannot separate "wrong units" from "capability missing" because the steered outputs never beat the low-complexity filter.

## Tags
unit: feature
form: replacement-model
method: transcoder
method-2: attribution
eval: prediction/simulation
eval-2: benchmark
goal: understanding
