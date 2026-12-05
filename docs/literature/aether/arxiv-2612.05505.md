# Language Model Circuits Use Fewer Neurons at Higher Learning Rates

- **Key:** arxiv-2612.05505
- **Authors / organisation:** Marcos Hernanz; independent (work carried out with the circuits-fewer-neurons project; compute on RTX PRO 6000 Blackwell GPUs)
- **Date:** 2026-12-03
- **Link:** https://arxiv.org/abs/2612.05505
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Circuit size is one of the first quantities reported about any mechanism, and it is routinely compared across models of different families and scales — a larger model has more components, a family known for concentrated circuits has smaller ones, sparsely trained models have tiny ones. Yet the models being compared were also trained with different peak learning rates, weight decays, token budgets and optimizers, and no one has measured how much of a reported count is the recipe rather than the behaviour. The authors ask a single narrow question: hold everything except the training recipe fixed, and see how far a circuit-size number moves. If it moves a lot, then every cross-model count in the literature is partly a statement about how the models were trained, and the comparison needs a reporting discipline rather than another method.

This matters to us because the folder's own thread has arrived at the same suspicion from a different direction (run 1421: a correlation computed across checkpoints is a statement about the training recipe). This paper is the cleanest controlled statement of it we have: the confounder is not merely suspected but deliberately manipulated, and the paper also supplies the second, basis-free count that does *not* move — which is the piece a predictive account needs.

## What they studied

Models: thirty-five decoder-only Llama-style transformers the author trained, at 90M, 153M and 371M parameters (nine, twelve and eighteen layers respectively; 13,824 to 55,296 MLP neurons at a position), all on the first 2.5B tokens of a sample of FineWeb-Edu with AdamW, differing *within a size only* in peak learning rate and seed — five rates from 0.0006 to 0.0096, spaced by doublings, and two to five seeds per rate. Plus an earlier 36-run grid that crosses weight decay with learning rate, plus 89 runs in total.

Public models, scored with the same code and trained by nobody in this paper: 1.5B OLMo-2 models from a weight-decay-by-learning-rate grid (one model per cell), the EvoLM series of 0.5B and 1B models across training lengths, and 48 small checkpoints from an optimizer comparison.

Behaviours: three grammatical "rules" in which one binary feature of a single source token decides the answer — determiner number, noun gender, and the kind of bracket that was opened — with verb form, a stored fact, subject-verb agreement and greater-than used for contrast.

Unit of analysis: the MLP hidden unit (neuron) at the deciding token position, in all layers; and, as the basis-free alternative, the right singular vectors of the difference between clean and corrupted MLP outputs per layer, which they call **directions**; and whole layers.

## How they did it

Each task is a set of prompt pairs differing in one token (the source), with a good and a bad next token; the behaviour is measured as the gap between their log-probabilities. Neurons are ranked at the source position by attribution — activation-minus-mean times gradient, with later MLPs held fixed, i.e. attribution patching against the mean baseline. For the top k of the ranking they measure two causal quantities only at the source: **necessity** (the share of the clean metric lost when those k neurons are set to their means) and **sufficiency** (the share of the clean-to-corrupted gap closed when those k receive their corrupted-prompt activations). The smaller of the two, over k, is the "curve"; the count is the smallest k at which it reaches one half. Because the count can depend on how good the ranking is, they repeat it with two stronger rankings — a per-neuron reordering and a learned soft mask trained to hold necessity and sufficiency above a threshold with as few neurons as possible — and take the best. Curves that never reach one half are rescaled to a half-height count. The direction count repeats the whole procedure with singular vectors as the unit; a **ceiling** (how much of the behaviour the MLPs at that position carry at all) tells you whether the direction count is even meaningful. A model only enters the analysis if it has learned the task, judged by accuracy on held-out measuring pairs. Every slope is a log-log least-squares fit with intervals; the decisive criteria for the loss, ranking, direction, public-grid, training-length and optimizer comparisons were written down before the scores they apply to were computed, and comparisons that were made after seeing the scores are labelled post hoc.

## What counts as an explanation here

Not a circuit in the discovery sense and not a description of a mechanism: the object is a **number** — how many MLP neurons, of an attribution ranking, are jointly necessary and sufficient for half of a one-binary-feature behaviour at one position — and its basis-free counterpart, how many residual-stream directions the same behaviour needs. The explanation is a measurement of sparsity, made comparable across models by fixing the behaviour, the ranking procedure, and now the training recipe. The paper is explicit that it tests no mechanism: the account of *why* large steps concentrate a feature is flagged as interpretation, and the mechanism remains open.

## How they judged success

Criteria fixed in advance (published in a table with their outcomes): at two learning rates that reach the same loss, the ratio of counts has its interval above one; past the best learning rate, where loss worsens, the count still falls; under the best ranking, the slope keeps at least half of its attribution value and excludes zero; directions show the effect only if their slope is at least a quarter per log-unit and excludes zero; public-grid, training-length and optimizer-family effects each had a numeric decision rule with an "undecided" middle. Controls: three rankings, the area above the curve (a threshold-free summary), each rule separately and leave-one-rule-out, the half-height count where curves flatten, seeds of one recipe as the yardstick for everything else, disjointness of ranking and measuring pairs checked and one rule rescored to bound its effect, and the necessity-versus-sufficiency split.

## What they found

The neuron count falls with the peak learning rate at every size, roughly in inverse proportion: at 153M it drops from 154 neurons per rule to 6.1 over a 16-fold range, a 25-fold fall with a log-log slope of −1.11 (−1.30 to −0.92); the slopes are −0.90 at 90M and −1.47 at 371M. The loss does not explain it: two rates with equal held-out loss differ by 2.67×, and past the best rate, where loss worsens by 0.027 nats, the count falls by a further 3.03×. The ranking explains part of it but not most: under the learned mask, the best ranking, the fall is still 14-fold with a slope of −0.89. Seeds of one recipe differ by 1.3 to 4.0×, an order of magnitude less than the recipe effect.

The direction count does not move: at 153M it stays between 2.8 and 3.4 across all five rates (slope −0.04), at 90M +0.11, at 371M −0.16 — about a ninth of the neuron slope in the one size where it is resolved. The layer count, which they had not predicted, *rises* from about one layer to about two. The rule is therefore not simplified at high learning rates; it is written in fewer neurons, spread over more layers. Two different rules share under one per cent of their neurons, and the same rule's top set is stable across prompt sets (intersection-over-union 0.83 to 1.00). With a fixed 16 neurons, the fraction of a rule controlled rises severalfold from the lowest to the highest rate — the reverse question a practitioner asking "how much can I steer with this budget" cares about.

Because the fall is faster at the largest size, comparing sizes can reverse: at the lowest rate the 371M model needs 2.31× the count of the 90M model, at the highest 0.37×. Comparing each size at the rate that gave its best loss puts them in no order of size at all.

In public models, the rest of the recipe matters too: the count falls about 1.45× per doubling of training tokens (mostly driven by one rule, and rising again at the longest budget), varies 21-fold across 48 optimizers and budgets, and in the OLMo-2 grid the weight-decay effect changes sign with the learning rate — six times smaller than low decay at the default rate, roughly thirty-six times larger at the highest. Optimizer family (per-coordinate Adam-like versus matrix-preconditioned) makes no resolved difference in the pre-registered comparison.

The authors propose three reporting practices: give the recipe (peak rate, weight decay, tokens, optimizer) with every count; only compare models whose recipes agree or are varied on purpose, and use several seeds; and print a basis-free count beside the neuron count where the ceiling is high enough to trust it. Their sensitivity summary — range over mean — is 2.4 for neurons and 0.19 for directions at 153M.

## Limits and open problems they name

The controlled result covers 90M to 371M parameters, one architecture, one optimizer, 2.5B tokens; sizes also differ in tokens per parameter (28 at 90M, 7 at 371M); the largest model does not train at the highest rate; and peak, summed and final learning rate move together, so which one matters is unseparated. Public models have one model per recipe, and ten of the grid's recipes are read only from model names. The claims are about three one-binary-feature rules and hold less well for the verb form and the fact; subject-verb agreement's apparent fall is largely the loss. Every count is an upper bound, since a better search could find smaller sets. Three scoring choices could bias counts — measuring pairs are not held out from ranking pairs (nearly complete overlap for gender), the attribution gradient omits later MLPs, and the curve is almost always set by necessity, i.e. by mean ablation — each is bounded with a check, but only for one rule in one case. The direction count is explicitly weaker evidence: a one-feature rule is likely to need few directions anyway, early-layer replacement credits downstream computation to the first layer, and subspace interventions can mislead. The mask's hyper-parameters were the first tried and untuned. The mechanism is untested.

## What we take from it

A **method** for us: when we report how many units or features a behaviour needs, report the training recipe beside the count and, wherever a basis-free equivalent exists, the count in that basis too — because the neuron count moved 25-fold with the learning rate while the direction count stayed flat. Read together, the two counts say the model learned *the same small set of directions* using very different numbers of coordinates, which is precisely the statement a predictive account wants and a neuron-count table alone cannot make.

A **measure** for us: the pair (neuron count, direction count) plus the ceiling is a *basis-sensitivity diagnostic*. If the neuron count swings and the direction count doesn't, we are measuring the optimiser's preference for a sparse coordinate basis, not the computation; if both swing, something about the rule itself changed. Any probe suite we build should compute this pair on every artefact it reports.

A **warning** for us, and the strongest version yet of the folder's confounder thread: circuit size, circuit overlap, SAE sparsity and "feature concentration" are all basis-dependent counts that inherit the training recipe. A cross-model comparison that does not match or at least report the recipe is not a comparison of mechanism.

An **instrument** we should borrow: the learned-mask selector that keeps necessity and sufficiency above a floor while minimising set size — the first minimal-set search in the folder that is both causal and trained, and the one ranking that shrinks the overstatement of the attribution-only count by half. And a **framing** worth keeping: the authors separate the question "how many units for a fixed share" from "how much share for fixed units", note that the second is what a practitioner steering a model actually cares about, and report both — the curve, not just its crossing point.

## Tags

unit: neuron | direction | layer
form: probe | causal-abstraction
method: attribution | patching | ablation | probing | weight-analysis | other
eval: ablation | patching | faithfulness | benchmark
goal: evaluation-of-methods | understanding | science
