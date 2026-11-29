# Efficient and accurate steering of Large Language Models through attention-guided feature learning

- **Key:** arxiv-2602.00333
- **Authors / organisation:** Parmida Davarmanesh, Ashia Wilson, Adityanarayanan Radhakrishnan; MIT / Broad Institute of MIT and Harvard
- **Date:** 2026-01-30
- **Link:** https://arxiv.org/abs/2602.00333
- **Kind:** paper
- **Read from:** full text (abstract, S1-3 with Discussion, complete references, Appendices A-E, all 18 figure captions; figures themselves are images and no plotted value is quoted)
- **Relevance to us:** 3 (central)

## What they wanted, and why

The authors' starting complaint is that concept steering works, but only by accident of hyperparameters: change which token position you read the activation from, or which blocks you perturb, and a concept that looked unstoppable becomes steerable or vice versa. They quote their own motivating numbers, showing that for one concept class the choice between reading one special token and another swings steerability from roughly three quarters of concepts to under a tenth, and in the opposite direction for another class. Their diagnosis is that the standard recipe treats a prefix-injected prompt as a binary treatment — either the concept is "on" or it is not — when in reality a prefix lands hard on some prompts and barely at all on others. They want a concept-vector extraction procedure whose three free choices (which token embedding, what label, which blocks) are all set by a single measured signal instead of by hand. The claimed payoff is both practical (more concepts successfully steered, at 70B scale) and scientific (a depth map of where concept information lives, per concept). It is the same group extending the RFM/AGOP extractor that the folder already holds an entry for, and it is explicitly addressed at that entry's weakest joint: hyperparameter selection.

## What they studied

Llama-3.1-8B, Llama-3.3-70B, Qwen2.5-14B and Qwen2.5-32B. The unit of analysis is again a **concept vector per transformer block** — but the thing being learned from is not the activation statistics themselves, it is a *soft label derived from attention*: how much the chosen query token attends to the prefix tokens. The benchmark is inherited wholesale from the prior paper they extend: 512 concepts in five classes (fears, topophiles, personas, experts, moods), roughly a hundred each, with the same training prompts (400 general statements, half with a concept prefix). A jailbreaking demonstration reuses the same pipeline with a refusal prefix.

## How they did it

The pipeline has three stages, each replacing a hand-set choice.

*Token selection.* At every block they pick one query position from a small menu of tokens that recur in every prompt (the chat-template header marker, the first assistant token, the closing header marker, the newline), choosing the one with the largest summed attention onto the prefix across the prefixed prompts. Their argument is that attention to the injected prefix is a cheap proxy for how much of the prefix's meaning the token has absorbed, and that the alternative proxy — the token whose embedding changes most in norm between prefixed and unprefixed prompts — is contaminated by positional effects.

*Labels.* Instead of labelling every prefixed prompt as 1, the label for a prefixed prompt at a block is the chosen token's attention mass onto the prefix, in the same units as the attention matrix; unprefixed prompts stay at 0. Linear regression, logistic regression and RFM all accept these soft targets; difference-in-means and PCA in their standard form do not, so soft labels are only compared within the supervised family.

*Blocks.* For each block, head and prefixed prompt they test whether the selected token's attention onto the prefix is larger than chance, using a permutation test over the eligible key indices — excluding the first token (an attention sink) and the token's own self-attention entry — with 500 permutations and a per-head significance threshold of 0.01. Counts of significant heads and prompts are averaged into a per-block "concept enrichment score", and blocks are ranked by it.

Steering is then the standard additive perturbation: a per-block vector, scaled by one coefficient swept over a small range, added to every token position of the chosen blocks, with the first block excluded following the predecessor paper's practice.

## What counts as an explanation here

Not a description and not a circuit. The object is a per-block direction plus a scalar *attention-derived activity score*, and the explanation is the claim that the *score*, not the direction alone, tells you where in depth and at which token the concept is actually being represented. The depth profile of enrichment scores is offered as the scientific reading: middle blocks for the small Llama, front blocks for the larger Llama and back blocks for the Qwen models, with bimodal profiles for topophiles and personas on the 70B. This is partial by construction — the mechanism behind the attention proxy is asserted, never derived, and the paper says outright that enrichment scores do not track raw attention magnitude perfectly.

## How they judged success

Inherited from the predecessor: five concept-class-specific questions per concept, answers scored by GPT-4o (the dated 2024-11-20 snapshot) as 1 or 0, best score kept across the coefficient sweep, averaged over the five questions into a per-concept score on a six-point lattice, and averaged over the class. One "steerability" number is then the fraction of concepts scored as successfully steered. Comparisons: the four fixed token choices with everything else held constant; attention-guided selection against a norm-difference selection; hard versus soft labels; top-ranked versus bottom-ranked blocks over a sweep of how many blocks to use; RFM versus linear regression; and an apparent dataset-size ablation (400 against 1200 statements).

## What they found

Token choice dominates, with a class-dependent sign: one header token steers around three quarters of fears while the token used by the predecessor paper steers about a tenth, and moods invert this. Attention-guided selection recovers most of the per-class best — the paper puts the fixed-token baseline at 49.3% of concepts steerable and attention-guided selection at 78.2% with the same extractor. Soft labels move it further, to above 90% of the 512 concepts, and the headline figure for the full framework on Llama-3.1-8B is about 95% against "less than 50%" for prior methods. Block ranking by enrichment score beats bottom-ranked blocks across the sweep of block counts; the best number of blocks is model-dependent, all blocks for the small Llama and around 70 for the 70B, with roughly half the blocks already comparable. Tripling the prompt set improves steering with soft labels and *degrades* it with hard labels, which the authors present as the strongest evidence that binary labels are the wrong signal.

## Limits and open problems they name

No limitations section. The authors concede three things in the Discussion: why these linear structures arise in training at all is unexplained, why a few hundred prompts suffice to extract them is unexplained, and the biological reading of a prefix as a perturbation is offered as analogy rather than evidence. They name no metric criticism of their own evaluation.

## What we take from it

(1) **A third free hyperparameter, named and scored.** Runs 1020-1024 in this folder all treated "last-token residual at layer L" as the observation; this paper shows that the token position is itself a hyperparameter whose effect on measured steerability can be larger than the extractor's, with opposite sign on different concept classes. For us that is a direct warning about any probe whose input is a single token position: the position is part of the hypothesis, not setup. (2) **Continuous per-example confidence instead of a binary class.** Using attention mass as a soft target is a cheap way to encode "this example is weakly positive" without discarding it, and it is the only change in the paper that improves under *more* data — the right shape for a signal that is real rather than incidental. (3) **A significance test as a block selector.** Permutation testing with a stated null (shuffling attention over non-sink keys), a stated number of resamples (500) and a stated threshold (0.01) is a block-selection rule we could copy verbatim; it is the cleanest example in this folder of choosing layers by a test rather than by a grid search.

## Tags

unit: direction | layer
form: steering | direction
method: attention-probing | RFM | weight-analysis
eval: downstream-task | human-rating | benchmark
goal: control/editing | understanding
