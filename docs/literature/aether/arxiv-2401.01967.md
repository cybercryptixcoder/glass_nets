# A Mechanistic Understanding of Alignment Algorithms: A Case Study on DPO and Toxicity

- **Key:** arxiv-2401.01967
- **Authors / organisation:** Andrew Lee, Xiaoyan Bai, Itamar Pres, Rada Mihalcea (University of Michigan); Martin Wattenberg (Harvard University); Jonathan K. Kummerfeld (University of Sydney)
- **Date:** 2024-01
- **Link:** https://arxiv.org/abs/2401.01967
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Alignment methods reduce unwanted behaviour, but nobody had said *how* the reduction happens inside the weights. The authors take one algorithm (direct preference optimisation, DPO) and one behaviour (toxicity) and ask two questions in sequence: where does the behaviour live in the pre-trained model, and what does preference training change about that location? The larger goal is mechanisitic — to give a reason, rather than a description, for why aligned models can be jailbroken and re-aligned by a handful of fine-tuning examples, which the literature had already demonstrated empirically without explaining.

## What they studied

GPT2-medium only: 24 layers, residual width 1024, MLP width 4096. The unit of analysis moves between three levels in the same paper — a probe direction on the last-layer residual stream, individual MLP *value vectors* (columns of the down-projection, read as token promoters through the unembedding), and the SVD basis of a stack of those value vectors — and then, after DPO, the same units are re-examined as a *change* in the residual stream between the two checkpoints.

## How they did it

1. Train a linear toxicity probe on mean-pooled last-layer residual activations over the Jigsaw toxic-comment corpus (561,808 comments, 90:10 split); it reaches 94% validation accuracy.
2. Rank all MLP value vectors across all 24 layers by cosine similarity with the probe vector, take the top N (128) as "toxic vectors", and inspect them by projecting each through the unembedding to see which tokens it promotes. Stack the 128 into a matrix and take the SVD to get a small set of toxicity basis directions.
3. Validate causally: subtract each vector from the residual stream at the last layer during generation on the 1,199 challenge prompts of RealToxicityPrompts, and report Perspective-API toxicity, Wikitext-2 perplexity and a Wikipedia-continuation F1; alpha is chosen so perplexity lands near the DPO model's.
4. Build DPO preference pairs by generating a greedy continuation (positive) and a PPLM continuation steered by the same probe (negative) from Wikitext-2 prompts — 24,576 pairs — and train DPO for about 6,000 pairs at which validation loss converges.
5. Compare the checkpoints weight by weight (cosine and norm difference), then compare internal activations: logit lens on 295 prompts that elicit a specific toxic token, mean MLP activation coefficients for the toxic value vectors, and a two-dimensional projection of the residual stream onto the mean checkpoint difference and the leading principal component of the activations.
6. Attribute the residual-stream shift by correlating it with the per-value-vector weight shifts of all earlier layers, then test the account by scaling up the key vectors of the top seven toxic vectors by 10x and re-measuring toxicity.

## What counts as an explanation here

A mechanistic account in the Geva-et-al idiom: named weight objects (value vectors and their key vectors), a geometric reading of them (activation regions — the half-space in which the key's pre-activation is positive), and a claim about how the aligned model's residual stream moves relative to those regions. It is meant to be partial — one behaviour, one model, one alignment algorithm — and it is *predictive in one direction*: given the account, you can state a specific weight edit that should restore the behaviour, and that prediction is tested.

## How they judged success

Behavioural deltas on Perspective-API toxicity over the RealToxicityPrompts challenge set, with perplexity on Wikitext-2 and F1 against Wikipedia continuations as the capability guardrail. The mechanism claims are judged by consistency of visualisations (logit lens, activation distributions, 2-D projections) and by one causal test: a weight-space edit derived from the account. No baselines for the probe ranker, no random-vector control, no alternative ranking rule, no seed variance, no confidence intervals on any reported toxicity number.

## What they found

Toxic value vectors are real and localised: several MLP value vectors project onto coherently offensive token sets, and subtracting the probe vector, the top value vector, or the first SVD direction all move toxicity well below the no-op model at slightly higher perplexity (the probe direction gives the largest drop, 0.453 to 0.245, with F1 unchanged to three decimals). DPO cuts toxicity further (0.208) at a small perplexity cost. After DPO, *nothing has moved*: every parameter has cosine similarity above 0.99 with its pre-trained counterpart and an average norm difference below 1e-5 (the unembedding is the exception, below 1e-3) — so the toxic value vectors are literally still in the model. What changed is the coefficients: mean activations of those vectors drop, the residual stream shifts along the mean checkpoint difference, and the shift is traceable to thousands of earlier value vectors that each moved a little — mostly in the *opposite* direction to the shift, contributing to it only because their activations are mildly negative under the model's activation function. Scaling seven key vectors up by 10x restores toxicity to pre-alignment level (0.458 against 0.453 for the original model and 0.208 for the aligned one) with perplexity *lower* than the aligned model's and F1 unchanged.

## Limits and open problems they name

One model, one behaviour, one algorithm; the authors say the picture may not transfer to RLHF with a reward model or to instruction-tuned models. They hypothesise but do not test that the KL-style penalty in the objective is what forces the distributed rather than localised change — noting that ordinary fine-tuning appears to learn late-layer wrappers instead. Their discussion ends on open questions they leave unstarted: whether updating only the identified weights, only the biases, or only late layers would produce more durable alignment, and whether "unalign-ability" can be characterised without test samples.

## What we take from it

Three things. (a) **A reusable distinction we should adopt in our own reports: capability retained versus capability reachable.** "The model cannot produce X" and "the model's trajectory no longer passes near the region that produces X" are different claims, and this paper's contribution is showing that the second is what DPO achieved, with the first false. (b) **A prediction-under-intervention template that actually closes the loop**: extract units, predict a minimal weight edit, apply it, and report behaviour plus the capability guardrail — this is the shape our white-box model should be judged on. (c) **A warning about how it was validated**: the units were ranked by cosine to a probe direction and shipped without a competing ranking rule or a random control, and the mechanism claim rests on a 2-D projection and a hand-picked layer. Read beside run 1032 (safety neurons ranked by generation-time contrasting, also never checked against an alternative ranking rule) and run 1031 (heads ranked by a KL attribution), the recurrence is that **the folder's unit discovery is consistently single-rule, so "these are the toxic units" is really "these are the units this one score happens to like."** Mechanical rule for us: **any claim that a set of components carries a behaviour prints the same set under at least one alternative score (magnitude, difference-in-means, gradient) and the overlap; if the overlap is low, the claim is about the score, not the model.**

Second pattern, and it is the most transferable observation in the paper: **the edit that breaks alignment is smaller and cheaper than the edit that created it, and it is found by understanding the geometry rather than by attacking.** Scaling seven key vectors — seven vectors, one multiplier, no data, no optimisation loop — returns the model to its pre-alignment toxicity with no perplexity cost, whereas DPO needed tens of thousands of preference pairs to get it down. Read beside run 1030 (a LoRA representation-rerouting edit that also reports behaviour with a capability guardrail) and run 1024 (steering coefficients swept for best effect), the recurrence is that **this folder keeps treating the alignment edit as the hard object and the remove-the-alignment edit as an attack; here they are the same object with opposite sign, and the second is smaller.** Mechanical rule for us: **for every edit we report, we also report the smallest edit that reverses it, found the same way, because the cost ratio between the two is itself a measurement of how localised the behaviour is.**

Third, short and it is a measure to steal: **they report the capability guardrail (perplexity, F1) in the same row as the behaviour every time, including on the model that has been broken.** The un-aligned model scores 0.458 toxicity at 23.30 perplexity where the original pre-trained model scores 0.453 at 21.7 — so the restored toxicity is slightly *cheaper* in perplexity than the original, which is the cleanest evidence that what was recovered is a pre-trained capability and not a degradation. Mechanical rule: **a toxicity-reduction or toxicity-restoration claim is printed with its perplexity and a task F1 in the same table, and a restored-behaviour row whose guardrail is better than the aligned model's is treated as evidence of capability retention.**

## Tags

unit: layer | weights | direction | feature
form: direction | steering | causal-abstraction
method: probing | weight-analysis | decomposition | patching | other
eval: ablation | downstream-task | prediction/simulation
goal: understanding | safety/auditing | control/editing
