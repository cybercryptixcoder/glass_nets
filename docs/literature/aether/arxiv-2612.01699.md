# Delivered Sooner: Learned Brevity Travels With a Reasoning Model's Feed-Forward Weights

- **Key:** arxiv-2612.01699
- **Authors / organisation:** Alexander Boesgaard Lorup; Openhagen
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.01699
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Reasoning models keep generating thinking tokens after the answer is already fixed, and that slack costs tokens and latency. The author had previously trained Qwen3.5-9B into Concise-9B by supervised self-training on its own short, correct traces, and the challenge paper here asks where in the network that learned brevity actually lives. Because both checkpoints are held, the trained weights can be moved between parent and child in both directions, so the question becomes a causal transplant rather than an observational diff. The larger aim is to locate a behaviour that training produced, rather than to fit a new control for it, and to say whether such a behaviour can later be written as a small program.

## What they studied

Every parameter of a 9B-parameter text backbone, compared between Qwen3.5-9B and its fine-tuned descendant (about a quarter of the coordinates had different values, while the input embedding and output head were left unchanged). The unit of analysis is a **parameter set**: the gate, up and down projections of all 96 MLP matrices, or a subset of them (one half of the layers, one projection family, one layer), plus attention and normalization tensors as controls. Behaviour is measured as generated thinking tokens, delivered correct answers and two lexical marker rates on 256 held-out questions, a 512-question replication set, 256 newly written problems, and a second lineage (DeepSeek-R1-Distill-Qwen-1.5B to ShorterBetter-1.5B) trained by RL rather than self-training.

## How they did it

For a parameter set S, the forward hybrid takes S from the child and everything else from the parent, and the reverse hybrid restores S to the parent's values inside the child; hybrids are built by copying stored tensors so no difference is rounded. Both directions are run on identical questions, seeds and serving batches, so each gives a share of the donor's token saving that the swap recovers or undoes. Placement was separated from update magnitude by a control mask that takes trained MLP weights from all 32 layers matched to the late-half edit in both the number of addressed and the number of changed weights and in update norm. A matched-size test transplanted equal numbers of changed weights from the MLP family and the attention family. To separate "finds the answer sooner" from "stops deliberating sooner", a short answer is forced out of each model's own saved trace every 2,048 tokens, and the stabilization point is the earliest readout after which every readout agrees with the final answer. Thinking text from all four checkpoint cells was decoded and scanned for reconsideration and verification markers, and the marker analysis was re-run as a registered replication on held-out questions whose thinking had not yet been decoded. A dose family was built by scaling the stored MLP update by a coefficient, and a rank-truncated factorization was used to test whether the change compresses.

## What counts as an explanation here

A **localization**: one named parameter set carries most of a trained behaviour, in both directions, with the remaining share priced rather than deleted. The claim has a sufficiency part (the set moved into the parent reproduces most of the saving) and a necessity part (the same set moved out of the child removes most of it), plus an account of *what* changed behaviourally (delivery rather than availability, fewer reconsideration markers, unchanged verification rate) and a statement that the update is not a stop switch. It is partial by construction: the author states that the change is broad, depends on the recipient model, and cannot yet be written as a small program. It predicts the direction and rough size of the same swap in a second lineage and on a shared component patch, and it predicts that a sparse rewrite of a few hundred thousand weights will not move generation length.

## How they judged success

Token means per question with 95% paired question-bootstrap intervals resampled within source; shares of the donor's saving recovered and undone; natural and final correct-answer counts under a registered lower-bound criterion on the accuracy difference (both accuracy measures must clear a minus-two-point margin); counts of correct answers delivered within a token budget; paired Spearman correlations of per-question savings; forced-readout stabilization depths; marker counts per trace and per thousand thinking tokens with a two-one-sided-tests equivalence bound; fraction of donor-to-parent next-token divergence removed at fixed prefixes; local response recovery measured against a fit-set constant predictor and a same-support rotated control; and a registered confirmation on further questions. Analyses are labelled registered or exploratory.

## What they found

The trained MLPs recover 83.31 percent of the donor's token saving when copied into the parent and undo 76.59 percent when restored out of the donor, with the same question set moving in both directions. The donor saved 29.92 percent of the parent's tokens on the main panel. On the late half of the layers alone the swap recovers 70.87 percent, and those are exactly the 16 layers with the largest MLP updates, so the paper's own matched control is what separates placement from magnitude. Attention or normalization weights transplanted alone did not shorten the long development traces. At matched size and matched changed-weight magnitudes, the MLP subset shortens reasoning more than the attention subset, a difference resolved on the replication and on a registered confirmation. The down projections carry the largest single-projection share, and the three projection families add to only about two thirds of the full swap, so they act jointly. The answer availability barely moves: by an 8,192-token budget a correct answer was available for 367 of 512 questions in the parent and 366 in the transplant, yet the transplant delivered 232 correct answers against the parent's 144. On identical partial traces, the transplant used 36.4 percent less remaining thinking after a correct forced answer (with the same final correctness) and 19.6 percent less after a wrong one, delivering 56 correct repairs in 192 continuations where the parent delivered 30. Reconsideration markers fell by 44.5 percent per trace while verification stayed near 0.5 per thousand thinking tokens in all four cells, and that split replicated on held-out questions under a registered equivalence test. The transplant lowered the closing token's probability at fixed prefixes, so it is not a stronger stop switch. On the registered accuracy test the transplant used 24.35 percent fewer tokens with final accuracy unchanged within the stated minus-two-point margin; on newly written problems that margin was not established. In the second lineage the brevity and the accuracy cost travel together with the MLPs. Scaling the update up buys more brevity at a growing accuracy risk while scaling it down lengthens reasoning without improving it. The effect did not reproduce in a third, Llama-family pair because there was no saving to transfer.

## Limits and open problems they name

The change is broad (over a billion changed weights) and compresses only partly: a rank-256 factorization keeps about two thirds of the saving and still stores hundreds of millions of parameters, while an activation-informed edit of about half a million weights changed thinking length not at all. The dial is one-directional. The effect depends on the recipient model, so the update is installable within a lineage but not yet portable as a program. The main evidence is one donor lineage at a fixed generation ceiling with few samples per question, intervals on a two-point accuracy margin are wide, and the "reconsideration" markers are lexical proxies that the author's own check does not tie to actual answer revisions. The local response reconstruction is measured at fixed parent prefixes, which are off-policy for the transplant, and fixed-prefix next-token agreement is explicitly said to be a poor guide to free-running behaviour.

## What we take from it

**A method and a template: the reciprocal transplant with the control mask.** The strongest part is not the number but the design — every "this subset carries the behaviour" claim is read twice, once as sufficiency and once as necessity, on the same questions, with a matched mask that separates placement from magnitude and a matched-size arm that separates one weight family from another. For our white-box model this is the cheapest available causal test of a claim about *which weights* implement a behaviour in a model we did not train: copy, restore, and match. **A warning:** a fixed-prefix readout (a probe of the next token, a steering vector's predicted effect) can point the *opposite way* from the trajectory the edited model actually produces. **A measure to adopt:** availability versus delivery — date when an answer is recoverable, not only whether it is produced. **And a hard boundary for weight-space programming:** a learned behaviour of this kind is not a short program.

## Tags

unit: weights | feature | layer
form: replacement-model | description
method: weight-analysis | ablation | steering
eval: ablation | patching | prediction/simulation | downstream-task | benchmark
goal: understanding | control/editing | debugging
