# Query Circuits: Explaining How Language Models Answer User Prompts

- **Key:** arxiv-2509.24808
- **Authors / organisation:** Tung-Yu Wu; Fazl Barez
- **Date:** 2025-09-29 (v2, ICML 2026)
- **Link:** https://arxiv.org/abs/2509.24808
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Circuit discovery has mostly been applied to one hand-made capability at a time — indirect object
identification, greater-than — on small models and curated prompt sets. The authors argue that this does not
answer the question a user of a deployed system actually asks: why did the model produce *this* answer to
*this* prompt. Their goal is a local, input-level explanation found inside the model itself, rather than inside
a surrogate such as a sparse autoencoder or a cross-layer transcoder whose reconstruction is itself in doubt.
They call the object a query circuit and treat it as a distinct task from capability circuits, not a special
case of them. Two obstacles stand in the way, and the paper is organised around them: the standard faithfulness
score is numerically unstable on real question sets, and the standard discovery methods return circuits that
are neither compact nor faithful on a single query.

## What they studied

GPT-2 Small (32,491 edges) and GPT-2 XL (1.5B, 2,235,025 edges) for IOI, and Llama-3.2-1B-Instruct (386,713
edges) and Llama-3-8B-Instruct (1,592,881 edges) for everything else. Data: the 1,000-query IOI set, 500
multi-operand addition questions and 500 multi-operand multiplication questions, the ARC Challenge test split
(1,172 items), nine MMLU categories chosen for high baseline accuracy (152 to 306 items each, astronomy being
the most-used at 152), and the Gender Bias dataset for the feature-level arm. The unit is the **edge** — one
residual-stream write of one attention head or MLP into one later node — with nodes being heads and MLPs and
IOI/attribution patching the graph convention.

## How they did it

An edge's importance is its indirect effect: replace the edge's propagated feature with the feature it carries
on a corrupted prompt, and measure the drop in a task metric, averaged over queries; edge attribution patching
replaces that two-pass intervention with an integrated-gradients estimate so every edge is scored at once. The
corrupted prompt is built by removing the cue that drives the answer — a third name in IOI, a different
operand list in arithmetic, and for multiple-choice items a generic stem with the options kept, which the
authors contrast with the MIB benchmark's option-renaming corruption that yields circuits keyed on option-ID
matching. Circuits are formed by greedy selection of the top-scoring edges up to a budget. The central move is
**Best-of-N sampling**: generate paraphrases of the query, score edges on each one, build one circuit from
each score matrix, evaluate each circuit on the original query, and keep the most faithful. Two accelerations
reuse already-built circuits — interpolating between the edge sets of two known circuits, and a
constraint-adaptive score matrix that records which tier each edge first appeared at — so that many circuit
sizes can be produced without repeating the LLM forward passes through a grid of edge budgets.

## What counts as an explanation here

An in-model subnetwork (a set of edges, hence implicitly of nodes) that reproduces the model's own decision on
one input, optionally read through SAE feature descriptions attached after the fact. It is deliberately
partial: no claim that the circuit is the model's causal mechanism, only that it is a sparse subnetwork whose
performance tracks the full model's on that query. It can predict one thing — the answer's logit difference
under the circuit versus the full model — and nothing about a different input.

## How they judged success

A new faithfulness metric, **Normalized Deviation Faithfulness**: the circuit's performance deviation from the
model on the query, divided by the model's own gain from the corrupted prompt to the original, absolute-valued
and clipped below at zero, subtracted from one. It is symmetric about the model's score and bounded in [0, 1],
whereas the standard Normalized Faithfulness Score is neither. Discovery methods are compared by average NDF
across a dataset at matched edge budgets, i.e. by the Pareto frontier over budget. Controls: two baselines
(score edges on the single query; average scores over the query and its paraphrases, which is what capability
circuit discovery does), random-edge circuits, complement circuits as a necessity test (low NDF for the
complement is read as evidence the capability lives inside the circuit), Gaussian-noise and edge-replacement
BoN variants as alternative ticket generators, Jaccard overlap against the averaged IOI capability circuit, and
paired Wilcoxon plus unpaired Mann-Whitney tests with effect sizes for the steering experiment.

## What they found

On MMLU, a 5,000-edge circuit — 1.3 per cent of Llama-3.2-1B-Instruct's edges — reaches about 0.6 NDF on
average, where the single-query baseline implies roughly 200k edges (51.7 per cent) are needed for the same
faithfulness; the paper's honest framing is that the baseline drastically overestimates the circuit's density.
BoN beats both baselines and its two fast variants on every task, and the fast variants still beat both
baselines. Adding paraphrases helps monotonically with diminishing returns, and a random-edge BoN variant stays
near 0.2 NDF until about 50k edges, then overtakes the baseline up to roughly 200k — the honest admission
that at large budgets random selection starts to win by lucky coverage. At 8B, a 5,000-edge circuit (0.3 per
cent) reaches 0.4 NDF while the baseline suggests a 300k-edge circuit (18 per cent) cannot. On IOI, circuits
from a query's paraphrases share 66 edges with each other, and averaged Jaccard overlap between the capability
circuit and query circuits is about 0.3, with 30 to 50 per cent of a query circuit's edges also in the
capability circuit. In the steering arm, the best-NDF circuit of a biased query removes about 0.810 of logit
bias on average against 0.234 for the worst (paired, p<0.0001, effect size r between 0.737 and 0.836), and the
unpaired split by NDF above 0.8 gives 0.912 against 0.320 logit with d of 1.043.

## Limits and open problems they name

Indirect effects ignore interactions between edges, and the authors say fixing this fully is NP-hard; they
call their account a first step. Everything is single-token outputs — option IDs, names, arithmetic answers —
because at tributing across edges for multi-token generation is unsolved in the literature they cite. There is
no automatic pipeline to label a circuit with human-readable concepts; the SAE reading is manual inspection of
a handful of nodes in one case study. They also concede there is no open SAE suite at attention-head
granularity, so an attention feature cannot be assigned to a specific head. Complement-circuit NDFs sit around
0.1 to 0.2 on multiple-choice data rather than near zero, which they explain as residual option-ID signal in
both the clean and corrupted prompts.

## What we take from it

- **Measure:** NDF is the cheap fix — take the standard score, absolute it, clip it — and the paper shows the
  unclipped version swings above one and below zero on real data. If we report faithfulness at all, report a
  bounded, symmetric deviation, and print the unbounded version beside it so a reader can see the instability.
- **Method:** paraphrase resampling as a way to average out gradient noise in a selection procedure. The
  score matrix from one prompt is unstable; the matrices from paraphrases are perturbations of the same pattern;
  take the best one measured on the *original* query. This is a selection procedure whose validity is checked on
  the input it explains, not on the paraphrase it was found on — a discipline worth copying.
- **Warning:** the capability-circuit circuit is not a bound on the query circuit. In IOI the 1,000-edge query
  circuit recovers under half of per-query performance while the capability circuit of the same budget recovers
  about two thirds of the dataset's. Reporting an averaged capability circuit as "what the model does" hides
  per-input variance the folder should quantify.
- **Warning:** the necessity test by complement is weak on real question sets because both circuit and
  complement retain some signal; a low complement NDF is evidence of necessity only when the floor is near zero.
- **Framing:** "local explanation" is a distinct task with its own metric, baselines and failure modes. For our
  goal, it stresses that a white-box model that predicts a *distribution* over inputs must also predict
  per-input which subnetworks are load-bearing, not just a characteristic circuit.

## Tags

- unit: circuit
- form: graph
- method: attribution, ablation, patching, other (paraphrase resampling)
- eval: faithfulness, sufficiency, ablation, benchmark
- goal: understanding
