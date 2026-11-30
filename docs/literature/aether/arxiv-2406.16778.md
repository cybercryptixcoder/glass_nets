# Finding Transformer Circuits with Edge Pruning

- **Key:** arxiv-2406.16778
- **Authors / organisation:** Adithya Bhaskar, Alexander Wettig, Dan Friedman, Danqi Chen; Princeton University (Princeton NLP)
- **Date:** 2024-06-24 (v3 2025-04-02)
- **Link:** https://arxiv.org/abs/2406.16778
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Automated circuit discovery had settled into two bad options: a greedy search that ablates one edge at a time and therefore cannot touch a large dataset or a billion-parameter model, and a one-shot first-order attribution that is fast but drifts from the full model's behaviour because it scores each edge as if every other edge were still present. The authors want the middle path — circuit discovery treated as the combinatorial optimisation it already is on paper, solved with gradient-based pruning rather than discrete search or linearisation. The larger goal is the field's standing one: a small subgraph that stands in for the whole network on one task, found reliably and cheaply enough that it can be run on models far larger than the ones interpretability usually reaches. They also want to know whether such a circuit still tells you something at 13B scale, which they test with a prompting-mode comparison.

## What they studied

GPT-2 Small (117M) on four circuit-finding datasets — single-template IOI, a 30-template IOI, Greater-Than, and Gendered Pronoun — plus two Tracr-compiled transformers with known programs (xproportion, 2 layers; reverse, 3 layers). Then a case study on the instruction-tuned CodeLlama-13B on a programmatically expanded Boolean Expressions task from BBH, comparing a zero-shot instruction prompt against a three-shot prompt. The unit of analysis is the **edge of the component-level computation graph** — the write from one node (attention head split into query/key/value/output, or an MLP) into a downstream node's read — with each node also carrying an active/inactive mask.

## How they did it

Their core move is to prune edges while replacing removed edges with corrupted activations rather than zeros, which is interchange ablation rather than structured pruning. To make an arbitrary set of per-node incoming edges expressible, they swap the transformer's additive residual stream for a **disentangled residual stream** that keeps every previous activation in a list and dynamically aggregates them per node. Each edge gets a relaxed binary mask trained by gradient descent through a hard-concrete distribution (Louizos et al.), with a Lagrangian term pushing realised edge sparsity toward a target that is linearly warmed up from zero. A second set of node masks multiplies into the edge masks; the authors added them because edge masks alone struggled to converge at high sparsity. Model weights are frozen throughout — the only learned parameters are the masks. At the end the masks are thresholded to {0,1} by binary search for a threshold that hits the desired sparsity exactly, giving one definite circuit. Crucially for evaluation hygiene, they depart from the prior convention and split each dataset into train / validation / test, discovering on train and reporting on test. Faithfulness is measured as KL between full-model and circuit outputs with non-circuit edges corrupted by interchange ablation, where the corrupted example swaps the task-relevant placeholder for another dataset instance; secondary metrics are circuit accuracy, logit difference, exact match, Kendall tau over the 00–99 range for Greater-Than, and a node-level ROC against hand-built manual circuits. Tracr runs use zero ablation, as in ACDC. For CodeLlama they run one pruning per prompting regime with FSDP across 32 H100s.

## What counts as an explanation here

A circuit: an edge-level subgraph of the component graph, which is a partial account by construction (the complement of edges is replaced by corrupted activations, not deleted from reality). It is predictive in a narrow, testable sense — you can run the subgraph forward and compare its output distribution to the full model's — and the paper's own case study is explicit that a circuit with a thousand-plus edges is still not humanly readable, so the deliverable is a *localisable* sparse object plus a faithfulness score, not a verbal mechanistic story. They use the circuit as an instrument (two circuits measured, intersected, and cross-applied), not as a text description.

## How they judged success

Four axes: (1) KL between full model and circuit under interchange ablation of non-circuit edges, on held-out test splits, against ACDC and EAP at matched sparsity, with sparsity swept to produce curves; (2) exact recovery of the canonical Tracr circuit for two programs; (3) scaling in examples, comparing KL and wall-clock at 200, 400 and 100K examples on one H100; (4) very high sparsity on a 13B model, judged by accuracy and exact match of the derived circuits in both prompting regimes and cross-regime, plus an intersection-over-union against random chance. Controls and secondary checks: exact match / Kendall tau as alternate agreement metrics, node-level ROC against manual circuits, per-edge edge-faithfulness (does an edge that matters to the model also matter to the circuit), and 12 random mask initialisations to check seed stability.

## What they found

On GPT-2 Small the circuits are consistently as faithful or more faithful than ACDC and EAP at matched sparsity, with the gap largest on the multi-template IOI and Greater-Than tasks; on multi-template IOI a circuit at 98.8 per cent sparsity performs as well as ACDC's at 96.8 per cent, i.e. over 2.65x fewer edges. At 96.6 per cent sparsity on the large IOI set, Edge Pruning reaches KL 0.20 on 100K examples in about 3,042 seconds, against EAP's 3.78 in 12,260 seconds and ACDC's inability to run at that size; on 200 examples the ordering on time flips and EAP is far faster. Both Tracr programs are recovered perfectly. On CodeLlama-13B the instruction-prompted circuit has 1,041 edges and the few-shot circuit 1,464 — 99.97 and 99.96 per cent sparsity out of roughly 3,872,820 edges — and they come within about 2 to 2.75 points of the full model in their own regime; the two share 653 edges, which is 62.7 per cent of the sparser circuit and about 1,700x more than chance; the intersection alone still scores well above chance, and each circuit cross-transfers to the other prompting regime with only modest loss. Their stated inference is that the two prompting modes lean on largely shared machinery rather than disjoint mechanisms. Appendix D adds the seed result: sparsity and faithfulness are stable across 12 seeds, but pairwise edge IoU across the 12 circuits sits around 0.5–0.7 — high, and far from one.

## Limits and open problems they name

On small datasets EAP is faster than Edge Pruning; the disentangled residual stream costs GPU memory, and the 13B runs needed 32 H100s for roughly 35 hours each, with a total budget around 5,000 GPU hours. Even at extreme sparsity a 13B circuit still holds a thousand-plus edges and resists interpretation. Most pointedly, they cite the interpretability-illusion critique: a circuit can be perfectly faithful to model outputs and still misstate the computation the full model actually performs, and they say better metrics are needed to catch that. They also flag, in the appendix on edge faithfulness, that circuit-finding can omit backup components and that a model may exhibit a Hydra effect which a circuit will not, and recommend verifying circuit-derived claims on the full model. The multiple-circuits question is left open, including how to define a circuit when components are redundant.

## What we take from it

Three things. **A method**: edge-level masking over a disentangled residual stream, with corrupted-activation replacement instead of zeroing, is the cleanest way to make "delete this dependency" differentiable without leaving the model off-distribution, and it is cheap enough to run at 13B. **A discipline**: they separate train / validation / test on circuit-discovery datasets, which almost no earlier circuit paper in this folder did, and it should be the default for us. **A measure and a warning**: their edge-faithfulness plot — model-importance against circuit-importance per edge, near-linear for important edges, with unimportant edges still perturbing the circuit — is a cheap, direct test of whether the sparse object is a proxy for the dense one, and their own citation of the interpretability illusion is the same conclusion several entries in this folder reached from the other direction: faithfulness to the model's output is not faithfulness to the model's computation. The seed result matters to us as a caution rather than a method: twelve terribly sparse circuits that are all faithful and mutually agree at only 0.5–0.7 IoU means "the circuit" for a task is a distribution, not an object, and any single extraction we publish should be presented as one draw from it.

## Tags

unit: circuit
form: graph
method: ablation, attribution, other (gradient-based edge-mask pruning with L0 regularisation)
eval: ablation, faithfulness, prediction/simulation, benchmark
goal: understanding, evaluation-of-methods
