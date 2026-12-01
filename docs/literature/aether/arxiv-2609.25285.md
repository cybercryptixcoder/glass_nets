# Attention as a Routing Graph: Live Circuit Extraction from a Single Forward Pass

- **Key:** arxiv-2609.25285
- **Authors / organisation:** Ash Manvi, Samreena Tajreen — Aquin Labs
- **Date:** 2026-09-21
- **Link:** https://arxiv.org/abs/2609.25285
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Circuit discovery usually means intervening many times: activation patching, ACDC-style search, attribution graphs. The authors say attention already records where the current forward pass sent information, so a cheap question is worth asking before paying for a search: if you keep a small subgraph of attention routes aimed at the answer token, does ablating it hurt the model more than ablating an equal-sized random set? The larger goal is a "live" sketch — bounded in cost by a handful of forwards rather than a head-by-head sweep — that carries real causal signal on tasks where the canonical circuit is already known. They frame the paper explicitly as a falsifiable bet rather than a method: if the sketch does not beat chance under ablation, the idea is dead.

## What they studied

GPT-2 Small as the main model, with induction replayed on GPT-2 Medium and Pythia-410M and IOI run on all three; 410M is the ceiling of the scale, so nothing above small open models is covered. Two synthetic, single-token-answer tasks: induction (target logit of the repeated-pattern completion) and indirect object identification (name logit difference). The unit is a **typed edge** $(layer, head, key position \to query position)$, collected into one edge set $S$ per prompt; the object evaluated is that set, not a head, a feature or a weight.

## How they did it

One forward pass. Each token position is a node; a typed edge exists where, at some (layer, head), one query position attended to one key position. BOS is banned as a key (it is an attention sink) and self-loops are dropped. Each edge is scored by the attention weight times the L2 norm of the pre-$W_O$ value vector at the key position — a cheap per-edge cousin of the weight-times-vector-norm decomposition the paper cites from Kobayashi et al., and explicit about not being an attention-rollout composition across depth. Extraction starts at the answer position (usually the last token), keeps its top-$k$ incoming edges, then walks backward a fixed number of hops from the source positions of those edges; defaults are $k = 15$ and four hops. Verification is an ablation of the attention weights on the kept edges with renormalisation of what remains, measuring the fall in the task score, repeated against ten random edge sets of the same cardinality. Per example they report the paired difference $g_i = \Delta_S^{(i)} - \Delta_R^{(i)}$, a 95% bootstrap interval for the mean gap, and a one-sided Wilcoxon signed-rank test that the extracted set's drop exceeds the random set's. Every cell uses $n = 100$ prompts with single-token answers after filtering.

## What counts as an explanation here

A **causal routing graph**: a sparse, typed edge set per prompt recovered without any search, meant to be partial and to be trusted only insofar as the ablation gap says so. The paper does not name features, does not train a dictionary, and does not claim any single edge is necessary or monosemantic. It is not meant to be complete — the stated product is "the sketch plus the check," and the authors say heavier tools remain the right choice when completeness is required. It predicts one thing: that breaking the kept routes costs more task score than breaking routes chosen by chance.

## How they judged success

The paired per-prompt gap between the kept set's score drop and the mean of ten random sets of the same size; a 95% bootstrap CI on that mean gap; a one-sided Wilcoxon signed-rank test at $p < 10^{-10}$; and a per-cell failure count defined as the number of prompts where the kept set's drop was no larger than the random mean. Controls are the same-size random edge sets (sampled uniformly), plus one ablation sweep over $k$ ($k = 5$ versus $k \ge 10$), over score weight (product versus raw attention), over layer range (early-only, late-only), and over prompt template and filler-padding. Cost is compared by counting forwards and by wall-clock against a head-by-head patch sweep. The released artifacts hold the per-setting gaps and all six intervals.

## What they found

All six task-model cells beat random with intervals excluding zero and Wilcoxon $p < 10^{-10}$. Induction on GPT-2 Small drops the target logit by about **4.42** for the kept set against **0.09** for random, a gap of **+4.33** with 95% CI **[+3.95, +4.72]** and **0** failures in 100; Medium's gap is **+1.51** with **19** failures and Pythia-410M's **+2.25** with **11**. IOI is cleaner on two of three models: Small **+5.16** and Pythia **+5.63**, both **0/100** failures, and Medium **+3.05** with CI **[+2.63, +3.46]** and **12** failures. Kept-set sizes grow with prompt length — about **71.0** edges for induction on Small but **195.0** for IOI on Small. On cost, extraction is one forward and the verification step about a dozen, against **145** forwards for sweeping every head once on GPT-2 Small, which the authors call a lower bound rather than the comparison of record. The recovered sets overlap the textbook induction heads (three previous-token and induction heads appear almost always on the worked example) but do not reconstruct the named circuit end to end — the authors stress that a strong gap means a working path was broken, not that the circuit was found. On the knobs, $k = 5$ is unreliable and $k \ge 10$ stable, an over-strict score threshold discards signal, late-layers-only fails while early layers alone recover most of the gap (consistent with induction routes forming early), and changing the prompt template or padding filler sentences does not kill the gap.

## Limits and open problems they name

The most important one is stated plainly and it is the one that matters for any random-edge baseline: verification zeroes attention on the kept edges and renormalises, while the control samples edges uniformly, so $S$ removes far more attention mass than an equal-sized random set does. Part of every gap is therefore a **mass effect rather than a routing effect**, and the authors say a mass-matched control would shrink the gap by an amount they have not measured. Also named: two synthetic tasks on small open models only, no transfer claim; $|S|$ grows with prompt length so fixed $k$ and hop depth will eventually under-cover; the score is a ranking heuristic, not a complete attribution method, and raw attention as the score is close enough to the product that either supports the headline; typical residual failure modes are a high-scoring distractor hijacking the walk, a hop budget too short for a longer path, and attention mass that simply is not causation.

## What we take from it

Three things, one of them a warning about our own planned null. **(1) This paper is the folder's answer to the circuit-edge permutation null, and the answer is that a uniformly-sampled control of the same size is not a fair null.** Because the outcome is measured with attention-zeroing that renormalises, an edge set is not just a set — it carries an attention mass, and a random set of the same cardinality carries a different amount of it. The paper's own words make this a confound they cannot price. Mechanical rule: **an ablation null we build matches the treated set on the quantity the intervention actually removes (attention mass, or activation norm under patching), not merely on cardinality, and if a mass-matched arm cannot be run the gap is reported as an upper bound on the routing effect with the unmeasured mass component named.** Any gap we quote against a uniform random set is an upper bound. **(2) Reporting the per-prompt fail count beside the mean gap is what makes a large gap interpretable.** A gap of +4.33 with 0/100 failures and a gap of +1.51 with 19/100 failures are different regimes, and only the pair says which; a mean over prompts is exactly the statistic that hides the prompts where the method reverses. Mechanical rule: **every paired comparison we report carries the per-item sign counts (wins, ties, losses) beside the mean and interval.** **(3) Cheapness is argued as a count of forwards against a specific baseline that the authors admit is a lower bound.** Mechanical rule: a cost claim names the baseline, gives the count in forwards, and does not dress a lower bound as the state of the art being beaten. Two secondary takeaways: the typed edge (keeping head identity, banning the sink, dropping self-loops) is a reusable extraction format for our own routing experiments; and the finding that early layers alone recover most of the gap while late layers fail is a concrete, testable layer-locality prior for induction-class tasks that our probe suite should check rather than assume.

## Tags

unit: head | circuit | layer
form: graph
method: attribution | ablation | other (attention-routing walk, no training)
eval: ablation | benchmark
goal: understanding | evaluation-of-methods
