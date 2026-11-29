# Some things are more Cringe than others: Preference Optimization with the Pairwise Cringe Loss

- **Key:** arxiv-2312.16682
- **Authors / organisation:** Jing Xu, Andrew Lee, Sainbayar Sukhbaatar, Jason Weston; Meta (correspondence: jingxu23@meta.com)
- **Date:** 2023-12-27
- **Link:** https://arxiv.org/abs/2312.16682
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

The field stores human feedback in two incompatible shapes: good/bad labels (binary feedback) and A-beats-B comparisons (pairwise preferences), and the training algorithms on each side have grown up separately. Binary methods — unlikelihood training, and its successor the Cringe Loss — have a useful property that comparison methods lack: they act on individual token positions inside a bad continuation. Pairwise methods such as DPO and PPO act only on whole-sequence likelihoods. The authors ask whether a binary method can be converted to consume pairwise data, and whether the conversion buys anything over the pairwise methods already published. Their answer is a margin-gated version of the Cringe Loss, which they test on a repetition-reduction task where the failure mode is measurable and then on a general instruction-following benchmark.

## What they studied

Two models at very different capacity: GPT-2 Medium supervised-fine-tuned on a large web corpus for the repetition task, and Llama-7b supervised-fine-tuned on ten thousand instruction demonstrations for the instruction task. The data are, in the first task, forty-nine thousand preference pairs generated automatically by sampling each prompt twice under beam-blocked and greedy decoding, where a pair survives only if the greedy arm actually contains a repeated trigram; in the second, the AlpacaFarm splits — ten thousand SFT demonstrations, ten thousand human preference pairs, twenty thousand unlabelled prompts used only for the iteration step. The unit of everything measured is the **whole model's behaviour**, not a neuron, direction or layer: win rate against one reference model, and a repetition count of the generated text.

## How they did it

The binary Cringe Loss pairs a standard cross-entropy term on the preferred sequence with a contrastive term on the rejected one. For each token of the rejected sequence it samples a competing token from the model's own top-k (k = 5 throughout), deliberately excluding the rejected token, and pushes the rejected token's score below that sampled competitor — the idea being to avoid the failure mode of plain unlikelihood, which lowers the bad token without controlling what rises in its place. The pairwise extension keeps both terms but multiplies them by a sigmoid gate on the sequence-level likelihood margin between the preferred and rejected response, so that the update is switched off once the preferred response is already comfortably ahead; the gate has a temperature controlling how sharply it switches and a bias controlling where. They contrast this with a hard-margin version that simply cuts the loss to zero past a threshold. They then iterate: train one round on the given pairs, sample four responses per unlabelled prompt from the resulting model, score them with AlpacaFarm's reward model, form a best/worst pair per prompt, and train a second round on original plus new pairs. Models are evaluated by AlpacaFarm's LLM judge over eight hundred and five prompts against one fixed reference model, averaged over three seeds.

## What counts as an explanation here

Nothing internal and nothing causal — this is an **algorithm paper, not an interpretability paper**. What it offers our survey is a worked example of what it takes to claim one training objective is better than another: an identical starting checkpoint, identical data, identical evaluator, identical iteration budget, and an ablation that removes the one distinguishing component. There is no claim about what the model represents, and no prediction about behaviour under intervention beyond "this loss will produce outputs the judge prefers".

## How they judged success

Two measures, and they matter for opposite reasons. On repetition, they count repeated trigrams per greedy generation against the human-written reference (whose own count is the floor) plus an F1 against human responses for quality. On instructions, they report the AlpacaFarm win rate from the LLM judge against a single opponent, over three seeds, and cross-check the pipeline against the numbers the benchmark's own paper reported for the same baselines. The ablation ladder is the real evidence: binary versus pairwise on the same converted data, soft margin versus hard margin on the same pairs, one iteration versus two for every method, and — the one that makes the comparison fair — two iterations of DPO run through the same sampling-and-reward loop.

## What they found

On instructions, pairwise Cringe reaches a win rate of 54.7 against the reference, with DPO at 50.2, PPO at 48.5, binary Cringe at 47.7, and the supervised model at 36.7 — and the ordering survives the switch from human preferences to simulated ones (54.5 for two iterations, against 46.8 for both DPO and PPO). The margin design is not incidental: the soft gate beats the hard cut in both iterations (52.0 against 47.8, then 54.7 against 49.9), and they attribute that to the gate supplying a gradient where the hard version supplies none. Iteration is the second finding: every method improves from round one to round two, and DPO improves by a similar amount when given the same loop (53.6), so the ranking is preserved rather than produced by the extra round. On repetition, both DPO and pairwise Cringe bring the repeated-trigram count near the human floor from a supervised model that repeats on average about fifteen times per response, while binary Cringe trails on that measure and — the point they lead with — actually ends *below* the supervised model on F1, whereas pairwise Cringe ends slightly above DPO on F1. Their diagnosed cause of DPO's repetition is a length artifact: the likelihood margin keeps climbing as both responses get shorter, because per-token log-probabilities are averaged over length, so the objective keeps finding shorter pairs to push apart. Pairwise Cringe is relatively immune because the contrastive term acts on tokens and so cannot be satisfied by truncation, and they report that the margin gate turns off for what they call length-only pairs.

## Limits and open problems they name

They note that whether adding such a term would help is testable and that they did not test it; they flag that how best/worst pairs are chosen from multiple generations is unexplored beyond picking the extremes of four; and they note the method can be combined with binary feedback by using both losses on the two data types, which they do not try.

## What we take from it

- **A loss-side explanation of a real model pathology, and it is worth stealing as an *instrument* for our own runs.** The DPO length artifact is a clean example of an objective's optimum differing from the intended target because of how a quantity is normalised, and the demonstration that a token-level term does not share it is the kind of localisation-of-cause our white-box model would want to claim. **Measure.**
- **The ablation ladder, not the headline win rate, is the transferable part.** Same checkpoint, same pairs, same seeds, same judge, and one component removed at a time — soft against hard margin, one round against two, and the competing method run through the competitor's own loop so it cannot lose on budget. **Method.**
- **Warning: every number in the instruction table except the PPO row comes from a judge and a reward model that are the same instrument family.** Win rates are the AlpacaFarm judge with documented agreement to human annotation, and the reward model used to build iteration-two pairs is AlpacaFarm's; nothing here is scored by an independent judge, so the 4.5-point gap between pairwise Cringe and DPO is a gap in one evaluator's opinion with three seeds and no interval printed. **Warning.**
- **Warning: the repetition task is a proxy whose automatic label is the same string feature the metric counts.** Pairs are formed by keeping exactly those greedy generations that contain a repeated trigram, and the evaluation counts repeated trigrams, so a model optimising the pair labels is being measured on the criterion that chose the pairs. **Warning.**

## Tags

unit: whole-model
form: description
method: other
eval: downstream-task | benchmark
goal: control/editing
