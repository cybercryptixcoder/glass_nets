# Can Graph Learning Learn Circuits?

- **Key:** arxiv-2608.08536
- **Authors / organisation:** Chester Tan, Moritz Lampert, Courtney Maynard, Ankit Ramakrishnan, Tina Eliassi-Rad, Ingo Scholtes; affiliations not printed on the HTML title block
- **Date:** 2026-08-09 (v1); v2 2026-10-16
- **Link:** https://arxiv.org/abs/2608.08536
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Circuit localisation is almost always done afresh for every model–task pair, which throws away whatever regularity exists between circuits in different models or on different tasks. The authors noticed that a circuit is itself a graph and asked whether the graph-learning toolkit — trained once across many labelled cases, applied to new ones — can localise circuits. Their motivation is not only reuse: intervening on one pathway can change the effect of intervening on another pathway that meets it at the same component, so pathway relevance is not always a sum of independent edge scores, and they prove that the leading interaction term of this kind is second-order. The larger goal is to make circuit localisation a prediction problem over graphs rather than a per-case search, and the paper is explicitly framed as a preliminary feasibility study.

## What they studied

Semi-synthetic transformers only: InterpBench models (Tracr-compiled RASP programs passed through Strict Interchange Intervention Training) plus 8 new Tracr-derived pairs added by the authors. 16 held-out model–task pairs in 16 groups, and a 25-pair cross-validation pool in 7 groups, drawn from 84 usable InterpBench pairs and the 8 added ones. Unit of analysis: the **edge** of a component-level computation graph — one pathway from an upstream component's residual-stream write to a downstream component's read, with attention heads split into query, key and value read pathways. No real-world language model is touched.

## How they did it

Every model–task pair is turned into a featured directed acyclic graph over components, where edge messages are computed from clean and corrupted prompt pairs and the gradients of the clean computation; attention query/key/value inputs are separate edges, and MLP blocks are single nodes. Their main method, Graph Circuit Learning (GCL), trains one graph neural network across many labelled pairs: features from heterogeneous nodes and models are aligned by per-feature 1-D attention, the graph (or its directed line graph) is processed by a directed GNN, representations are pooled over token positions and prompt pairs, and a shared linear readout emits one circuit-membership logit per edge, trained by class-weighted binary cross-entropy against the ground-truth mask. They compare a no-message-passing control (same architecture, all message passing removed, hyperparameters tuned separately), an adaptation of the PGExplainer edge-mask generator fitted per pair without ground truth, and reruns of ACDC, EAP, EAP-IG and edge-wise and node-wise Subnetwork Probing on the same split. Scores become circuits by top-k or backward greedy sampling at ten sparsity levels from 0.001 to 1, with head promotion applied for comparability. Hyperparameters, training duration and sampling rule are chosen by grouped five-fold cross-validation over 46 GCL configurations, then the selected predictor is retrained on all 25 pairs with five seeds.

## What counts as an explanation here

A score per edge, thresholded into a sparse subgraph. The explanation is a graph, but its validation is against a circuit known by construction, so the object being produced is a *prediction* of somebody else's circuit rather than a mechanistic story. It is explicitly partial: the authors say they are not identifying the best architecture, only showing the formulation is natural and can be competitive.

## How they judged success

Primary metric: edge AUROC computed with the trapezoidal rule over ROC points at the ten sparsity levels, summarised as mean and median across the 16 held-out pairs with seed-level standard deviations for methods run with five seeds. Secondary: average precision against the ground-truth mask; circuit–model distance (CMD, area between one and the faithfulness curve, lower better) and integrated circuit performance ratio (CPR, area under the faithfulness curve, higher better), both of which need no ground truth; and precision/recall at each sparsity level plus under a "no larger than ground truth" budget. Controls: the no-message-passing GCL, a second AUROC protocol that thresholds at every distinct score, and a split built so that related pairs (matched on program template, normalised program structure, certified semantic equality, equal mapped circuits, or role-preserving isomorphism) never straddle train and test.

## What they found

The cross-validated GCL configuration scores a median held-out edge AUROC of 0.946 with interquartile interval [0.841, 0.980], and removing message passing drops the median to 0.926. On the same split the adapted PGExplainer reaches a median of 0.950, ACDC 0.945, edge-wise Subnetwork Probing 0.935, node-wise 0.893, EAP 0.941 and EAP-IG 0.973 — so the new methods rank second and third by that measure. The picture inverts on the behaviour-based metrics: GCL's average precision is 0.489 against 0.615 for EAP-IG and 0.581 for ACDC, and its CPR is 0.820 against 0.956 for ACDC and 0.952 for edge-wise Subnetwork Probing, i.e. the circuits that best match the known edges are not the ones that best preserve behaviour. Precision on a ground-truth-sized budget is the sharpest negative: GCL gets median precision 0.534 and recall 0.462, while ACDC gets 0.708 and 0.562 and EAP-IG 0.583 and 0.583, and the median ground-truth circuit contains 5.7 per cent of the edges. Switching the AUROC protocol to all score thresholds reorders the field entirely — ACDC rises to median 0.979, PGExplainer falls to 0.887 below GCL's 0.945, and the message-passing cost for GCL widens from 0.946-versus-0.926 to 0.945-versus-0.858.

## Limits and open problems they name

Semi-synthetic ground-truth circuits only, so the conclusions are limited to that setting; they name the absence of unique or provably correct ground-truth circuits for real-world transformers as the reason. The results are preliminary and the comparison "does not establish that GCL is the strongest circuit-localization method". The no-message-passing control does not show that the second-order interactions are the only reason message passing helps. On the all-thresholds protocol cross-validation picks a different GCL configuration and its ranking changes, so the authors designate the sparsity-level protocol primary for comparability but do not resolve the disagreement. Future work: larger real-world models with faithfulness metrics, taking the virtual-weight form of the edge as a label rather than activations-derived supervision, broader graph representations, and combining ground-truth supervision with a faithfulness objective.

## What we take from it

A **warning**, and the cleanest one the folder has for the metric side. (1) AUROC over sparse labels is a poor guide to a usable circuit: with the ground truth averaging 5.7 per cent of edges, all seven methods sit between 0.89 and 0.97 on AUROC while their ground-truth-sized precision ranges from 0.381 to 0.708, so an AUROC table can rank methods almost oppositely to the question anyone actually asks. (2) The protocol, not the model, decides the ranking: one table built over ten sparsity levels and another over all thresholds put ACDC first and last and move a single method from above to below its own ablation. (3) The comparison between a ground-truth-supervised learner and faithfulness-optimised masks is the empirical form of the folder's standing split between matching a mechanism and reproducing behaviour — GCL wins on edges, Subnetwork Probing wins on behaviour, and neither is the better circuit. A **framing** we can borrow: their virtual weight, the write projection followed by the read projection, is a parameter-space account of why an edge means anything, printed beside the activation-level intervention the benchmark actually uses, and it is exact only for models without normalisation layers — which is a precise statement of where our own weight-side reading would have to be qualified. A **dataset** shortcut: their grouping rule (five checks, including role-preserving circuit isomorphism) is the cheapest way to stop a split from leaking near-duplicate tasks.

## Tags

unit: circuit
form: graph
method: decomposition | attribution | other
eval: faithfulness | benchmark | prediction/simulation
goal: evaluation-of-methods | understanding
