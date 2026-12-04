# Remove, Compensate, Fold or Factorize? Benchmarking FFN Neuron Pruning in LLMs

- **Key:** arxiv-2612.05711
- **Authors / organisation:** Jose I. Mestre, Alberto Fernández-Hernández, Cristian Pérez-Corral, Vicent Navarro Arroyo, Manuel F. Dolz, Enrique S. Quintana-Ortí; Universitat Jaume I, Castelló, Spain
- **Date:** 2026-12-03
- **Link:** https://arxiv.org/abs/2612.05711
- **Kind:** benchmark
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Published numbers for structured pruning of feed-forward blocks are hard to compare: each report picks its own models, its own removal budget, its own calibration set and its own post-pruning recovery, so a difference between two papers cannot be attributed to the selection rule that the papers are nominally about. The authors wanted a benchmark in which the method is the only thing that varies. The larger goal is to work out how much of a pruning result comes from *choosing which neurons to drop* and how much comes from *repairing the damage afterwards* - which is the same decomposition interpretability needs when it claims that a set of units is the important one.

## What they studied

Six decoder models in BF16 from five families: Llama-2-7B, Qwen2.5-7B, Qwen3-8B, Mistral-7B-v0.1, Gemma-2-2B and Pythia-410M (the last with a GELU feed-forward and biases, the others gated). The unit of analysis is the feed-forward neuron - in the gated form the triple of a gate row, an up row and a down-column entry - and the operations act on sets of them. Twenty-eight published methods plus four controls, grouped by what they do to a neuron: delete, delete and compensate, merge or fold, project to low rank, prune depth, or mask unstructured.

## How they did it

Every method runs from its own public code with the authors' recipe; patches are minimal - chiefly undoing assumptions about the architecture that a newer model breaks - and where a recipe is silent a shared default is used. Two settings are compared. In the *native* setting each paper's own recipe is followed at 20, 30, 40 or 50 percent of total parameters (embeddings included). In the *FFN-only* setting the allocation is fixed - the same fraction of neurons removed from every layer, widths rounded to multiples of 128 - so only the selection rule and the treatment differ across fourteen methods and two controls, Random and Magnitude (smallest weight norm). A third arm adds one shared repair to every selector: a ridge least-squares refit of the down-projection on the kept neurons' activations, taken from calibration data, which replaces each method's own compensation so that selection is isolated. Calibration is 128 sequences of 2048 C4 tokens with 128 disjoint validation sequences unless a recipe sets otherwise, and the refit's regulariser is chosen per layer on validation. Metrics are WikiText-2 and PTB perplexity, seven-task zero-shot accuracy, five-shot MMLU, alongside compression time, peak memory and prefill/decode latency, the latency measured both eagerly and under CUDA graphs. A paired bootstrap over questions with Holm correction tests the leaders at 30 percent. Each method uses one seed.

## What counts as an explanation here

Not an explanation of the network - a controlled comparison of the *set* of units a method keeps. The implicit claim being tested is that a selector encodes knowledge about which neurons matter; the shared refit is the instrument that separates that claim from the claim that the repair can paper over an arbitrary choice. Understanding here takes the form of an accepted benchmark protocol: matched allocation, matched calibration, one shared repair, and multiple quality axes reported together.

## How they judged success

Zero-shot accuracy across seven tasks and MMLU as quality, WikiText-2 and PTB perplexity as a second quality axis, peak memory and batch-one prefill and decode latency as the efficiency axes, compression GPU-hours as cost. Controls are Random deletion, Magnitude deletion, random-with-refit, and magnitude-with-refit; comparisons are paired by (model, ratio) pair with a paired bootstrap and Holm correction.

## What they found

Numbers below are from the FFN-only table at 30 percent removed unless stated.

- The refit is the dominant effect for naively chosen sets: Magnitude without repair sits *below* Random in zero-shot on most pairs, and with the refit it gains between 6.5 and 24.6 points and beats Random in every pair. The same pattern holds for Model Folding, Mag-sp and DepGraph.
- Averaged over pairs, the gap between the best and worst selector shrinks from 15.1 to 7.8 points once the shared refit is applied. Selection still matters afterwards: on the 7-8B models random plus refit sits 2.7 to 8.3 points under the best refitted selector, and on the 410M model magnitude plus refit is the best of the refitted selectors.
- Methods that prescribe their own recovery (FLAP, OSSCAR and Putri) barely move under the shared refit - a shift of under one point on the gated models - which is evidence that their compensation is doing the work their selection is credited with.
- Ranking at equal width is flat among the leaders: OSSCAR is within 1.2 points of the best in all 24 pairs and leads by more than one point in only three, and no sub-one-point difference survives Holm correction. On the smallest model the ordering breaks: several methods fall below random at the 20 to 30 percent band.
- MMLU degrades faster than zero-shot - in every gated pair the best method keeps a smaller fraction above chance on MMLU than on zero-shot, and 22 of 82 MMLU cells are under 30 percent.
- In the native setting, removal-based and compensation-based methods beat every merging, projection and depth method in 20 of 24 pairs including all 7-8B pairs. LoRA recovery adds 0.2 to 16.7 zero-shot points.
- Pareto progress is small: at 30 percent on Llama-2-7B the best structured entry reaches 60.2 zero-shot against 66.9 dense (AMP), while the best compression per unit accuracy in that table is a merging method with 41.3 MMLU and a decode time well below dense.
- Efficiency: at equal width, eager batch-one prefill falls but decode does not; under CUDA graphs, halving width cuts decode latency by 13.0 to 19.5 percent and depth pruning by 30.5 to 40.8 percent. Unstructured masks and masked compensation give no memory or latency benefit when the kernels stay dense. Methods whose widths are not multiples of 128 can be *slower* than dense until aligned.

## Limits and open problems they name

One seed per run, so all comparisons are point estimates; the paired test covers only six methods on three models. Methods were not ported beyond their released code, so a method whose code is broken or incomplete is represented as it ships. Some methods cannot run natively under grouped-query attention, so a subset is evaluated only on Llama-2-7B and the tiny Pythia. The refit is a single reconstruction rule (ridge on the down-projection) and the authors present it as the basic repair, not as the best one. Perplexity is not restored by any method. Latency is measured on one GPU and only at batch one plus two larger settings. The benchmark covers feed-forward width only, with depth, low rank and unstructured masking represented by a handful of methods each.

## What we take from it

- **A control, not a method.** The shared refit is the single most transplantable thing here. If we report that a set of units carries a behaviour, our own run needs a repair arm on the same set - refit what survives the removal and re-measure - so the difference between the two reports is the part of the claim that belongs to selection.
- **A measure.** Judge a selector, a probe or a circuit by its position on the quality/cost frontier, not by one accuracy number: the flat leaderboard among the best refitted selectors and the crossing orders at different sizes show that one axis is not enough and that a gap under a point is noise.
- **A framing.** A "which units matter" claim confounds three things - the selection rule, the repair rule and the width budget - and any published comparison that does not vary them independently is reporting their sum.
- **A warning.** Different quality metrics order the same methods differently; MMLU falls faster than zero-shot here, so any claim that an internal summary preserves "capability" must name the metric.
- **No shortcut on prediction.** Nothing in the paper forecasts anything about the network from its weights; the only thing that generalises is the protocol.

## Tags

unit: neuron
form: replacement-model
method: ablation
eval: downstream-task
goal: evaluation-of-methods
