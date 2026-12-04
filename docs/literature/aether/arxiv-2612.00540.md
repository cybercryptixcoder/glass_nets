# Predicting LLM Benchmark Performance from Few Labels: LLM-Rated Item Difficulty and Hierarchical Shrinkage for Cold-Start Evaluation

- **Key:** arxiv-2612.00540
- **Authors / organisation:** Het Patel, Suki Wang, Dawon Ahn, Evangelos E. Papalexakis (University of California, Riverside; Roblox / University of Southern California)
- **Date:** 2026-11-30
- **Link:** https://arxiv.org/abs/2612.00540
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Anyone choosing a system needs a guess at how it will fare on tasks of their own, and cannot afford to run every system on every item. A predictive evaluator answers the item-level version of that question: give the probability that a named system solves a specific unseen item, without running it. The authors enter a competition that makes this concrete as a cold start — the test benchmarks are absent from training, and only a handful of outcomes on other items of the same benchmark are revealed. Their report is an anatomy of where a prediction can come from when almost no labels exist: what the system is, what the item says, and what a few revealed answers imply about this benchmark. They are explicit that the interesting result is the contribution and its decay per piece, not the leaderboard position.

## What they studied

The unit is a **response pair** — one subject (a system fixed by model, harness and reasoning effort) crossed with one item (a benchmark question or task) — and the predicted quantity is the probability of a correct 0/1 outcome. Data is the public measurement-db release: 160 binary item-level benchmarks, with only four input fields used (subject name, item text, item character length, benchmark identity). Thirteen benchmarks are held out as pseudo-hidden development data, chosen to span knowledge, maths, coding, agentic, legal and multimodal work, giving 819 subject–benchmark pairs. Revealed outcomes are simulated at budgets of 0, 1, 3, 7, 15 and 31 items per pair.

## How they did it

The final probability is a logistic transform of a logit that sums three separately-motivated quantities. **(a) Subject prior:** a small feed-forward network (385 → 256 → 64 → 1) reads a sentence embedding of the subject's *name* plus the item's log length and predicts relative system strength; a per-benchmark bias is learned during training and then thrown away, so the network learns only which systems beat which, not how hard any benchmark is. Its logit is halved in the final sum. **(b) Item rating:** a truncated opening of the item (up to 3,000 characters) goes to a small frontier model under a fixed prompt, which is asked for the share of frontier-class systems expected to get it right and for one of nine domain labels; the reply becomes a logit, scaled by a hand-set weight that depends on the assigned domain, and the ratings are cached by a hash of the text. The prompt deliberately pins a fixed generation of reference models rather than "the current best", to keep headroom for ranking items. **(c) Three corrections:** scalar shifts fitted at prediction time on the revealed outcomes by six Newton steps with a pull toward zero — a benchmark level, a subject-on-benchmark level, and an item level built from *other subjects'* answers to the very same item. The pull strength sets how many labels each shift needs before it moves. The authors also ablate each piece in turn, vary the number of evaluated subjects per benchmark by keeping only two, and correlate the rating with observed item accuracy within each benchmark.

## What counts as an explanation here

A **probabilistic predictive model of a black-box response**, with no claim about mechanism. The "explanation" of why a particular item is hard is a *judgment* supplied by another model reading the item text — a rating, not a decomposition. What makes the entry interesting for us is that it is the folder's clearest case of prediction that is **per item and evaluated on items the predictor never saw**, with the value of each information source priced separately at each label budget.

## How they judged success

Brier ALC: the Brier score averaged across the six reveal budgets with weights skewed toward small budgets (half the mass on three or fewer outcomes), with a flat 0.5 predictor scoring 0.250 at every budget. Baselines are outcome-only: an empirical mean, a shrunk mean, a hierarchical mean (benchmark level plus subject level), and their three shifts applied over a flat logit. Controls are ablations of each term and of each shift, a two-subject-per-benchmark variant averaged over 20 random draws, within-benchmark Spearman correlation of the rating against observed accuracy on items with at least three responses, and a check of the approach-0.5 base rate.

## What they found

**The overall gain is real but modest, and it is decomposed cleanly.** Brier ALC is 0.194 against 0.229 for the hierarchical mean, ahead at every budget and on ten of thirteen benchmarks; behind on three (a difficulty-saturated reasoning set, an agentic set, and a live software-engineering set). Of the 0.035 gap, item-level pooling and the rating each contribute roughly 0.016 and the subject prior the remainder.

**Before any label exists, the rating is the only thing that moves.** Budget-0 Brier falls from 0.245 with the prior alone to 0.221 with the rating added (0.250 for a flat predictor). The rating's correlation with observed item accuracy is +0.91 on one knowledge benchmark and +0.59 on another, weak to moderate on six more (+0.09 to +0.34), and near zero or negative on an agentic benchmark and a multimodal one whose images were not in the data; the average is +0.23. Domain weights were set from those correlations at domain level (knowledge 1.0, reasoning 0.8, coding 0.6, legal/medical/finance 0.5, agentic and multimodal 0), which also throws away the moderate signal on one benchmark the rater happens to label as agentic.

**Text features learned inside benchmarks do not transfer across them.** Adding item-text embeddings to the subject prior produced item rankings slightly *anti*-correlated with true difficulty on a held-out benchmark and worsened its score; the authors read this as the network using text features to tell training benchmarks apart rather than to judge items. The prior is the smallest term — switching it off costs about 0.002 ALC.

**The largest term only works when subjects are shared.** The item-level correction is the biggest single contributor at high budgets (0.029 ALC at budget 31 against 0.015 for the subject shift), but it needs several subjects on the same item. Restricting to two subjects per benchmark degrades it to 0.214, and it then contributes essentially nothing — so the reported DEV score is optimistic for sparsely covered benchmarks.

**A damped prior is better than a confident one**, the damping factor and every strength being tuned on the same thirteen benchmarks reported in the tables, which the authors flag as in-sample selection.

## Limits and open problems they name

All hyperparameters (damping, three strengths, domain weights) were chosen on the same DEV set they report, so DEV rewards may not be what other benchmarks reward; nothing was checked outside DEV. The rating is a domain-specific signal and is weak or absent outside knowledge benchmarks, and its domain label is itself a model output. Rating costs one paid API call per unseen item, and calls that fail or return unparseable output are silently replaced by a neutral rating (the authors report a failure rate of one to two percent broadly, rising to about a fifth on one benchmark whose rater tends to attempt the problem rather than grade it). One agentic benchmark's items all exceed the 3,000-character window and share only four distinct openings, so they are indistinguishable to the rater. Item-level gains depend on subject density. Training is not bit-deterministic across machines.

## What we take from it

- **Method (the cold-start ladder).** Three information sources, each acting at a different label budget: a prior that needs nothing, a text-derived judgment for the item, and pooled outcomes that only become available once *other* items share a structure. For us this is the right shape for a per-item predictor: state, for every prediction, which terms are active and how many labels each has behind it.
- **Instrument (the budget-resolved score).** Reporting a single average accuracy hides the fact that a predictor and its baseline diverge in *where* they gain. Scoring at explicit label budgets and printing the whole curve, plus the per-benchmark table, is a cheap way to make a claim falsifiable across regimes rather than on average.
- **Warning (text features are benchmark fingerprints).** Item-text features added to a prior learned *within* training benchmarks ranked held-out items slightly backwards. Mechanical rule for us: **any feature that improves in-distribution item ranking is tested on items from unseen sources before it enters a predictor, because the network will use it to detect provenance if provenance is all it explains** — and the diagnosis of "fingerprint, not difficulty" is available from the sign flip alone.
- **Warning (pooling is a shared-subject assumption, and it is invisible in the headline number).** The strongest term drew its strength from many subjects answering the same item; cut it to two subjects and the term vanished. Mechanical rule for us: **a predictor that pools across related units ships its score under the sparse regime it may meet at deployment, because the pooling term is exactly the one that dies first when units stop sharing an item.**
- **Framing (rating the reference class is part of the instrument).** Pinning "frontier models from generation X through 2025" instead of "the best models now" was chosen to preserve item-to-item spread; in a white-box setting the analogous decision is what the probe is asked to be comparable to. Mechanical rule: **a judgment elicited from a model ships the reference class it was elicited against, and a domain-level weight that is set from the same data it is scored on is labelled as tuned, not learned.**

## Tags

unit: whole-model
form: replacement-model | probe
method: probing | other
eval: prediction/simulation | benchmark
goal: evaluation-of-methods | understanding
