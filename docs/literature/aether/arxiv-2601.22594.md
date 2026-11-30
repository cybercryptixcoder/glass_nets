# Language Model Circuits Are Sparse in the Neuron Basis

- **Key:** arxiv-2601.22594
- **Authors / organisation:** Aryaman Arora (Stanford, Transluce); Zhengxuan Wu (Stanford, Transluce); Jacob Steinhardt (Transluce); Sarah Schwettmann (Transluce)
- **Date:** 2026-01-30 (v1), 2026-06-11 (v2)
- **Link:** https://arxiv.org/abs/2601.22594
- **Kind:** paper
- **Read from:** full text (v2 HTML: abstract, §§1-8, appendices A-H, references skimmed)
- **Relevance to us:** 3 (central)

## What they wanted, and why

Interpretability of transformer internals has settled on the premise that single MLP neurons are not the units the model computes with, and that a learned sparse basis (SAE, transcoder, cross-layer transcoder) is needed before circuit tracing can be attempted. The authors want to test that premise rather than assume it. Their claim is that the premise is largely an artefact of *which tensor* is treated as the neuron basis: most circuit work compares sparse dictionaries against the post-down-projection MLP output, which lives in `d_model` and is not a basis the architecture privileges, rather than against the pre-down-projection activation, which sits behind an elementwise nonlinearity and therefore is. The larger goal is circuit tracing without the training cost, the reconstruction error, and the feature-splitting/absorption pathologies that sparse dictionaries bring with them.

## What they studied

Llama 3.1 8B (base for the sparsity sweeps, Instruct for the case studies), with Gemma-2-2B and Gemma-2-9B as a cross-architecture check; Llama Scope 8x MLP SAEs and Gemma Scope SAEs at 16k and 65k widths. The unit of analysis is **the individual MLP neuron at a specific token position** — one coordinate of the pre-down projection activation `h^(i)_{j,v}` — set against four rival node types (MLP output coordinates, attention output coordinates, residual-stream coordinates, and SAE latents on each). Circuits are sets of neurons plus a directed weighted edge set between them.

## How they did it

Circuits are built by scoring every node with a gradient attribution and greedily keeping the top-k; the sweep varies k by varying the score threshold. Two attribution methods are compared: the current standard, IG-activations (integrated gradients interpolated over the node's own value between the counterfactual and the original activation, 10 backward passes), and RelP, which they apply to individual neurons for the first time. RelP runs the ordinary forward pass but backpropagates through a *replacement* model in which each nonlinearity is locally linearised: RMSNorm's denominator, SiLU's sigmoid, and the attention softmax weights are frozen at their input values, and gradient through multiplicative interactions is halved (the LRP half rule, with a conservation proof in Appendix B). This makes attribution a single backward pass. Edges are scored as attribution *flow* — the edge attribution renormalised by the target neuron's total attribution — and pruned by magnitude; stop-gradients at intermediate MLPs switch the score between total and direct effect. Circuits are then evaluated on held-out SVA pairs under mean ablation of the complement, and on the Mechanistic Interpretability Benchmark (MIB) circuit-localisation track. Case studies on Llama 3.1 8B Instruct trace multi-hop state capitals, addition, multilingual antonyms and user modelling, cross-checking neuron *descriptions* from a prior automatic-description model against attribution-based AUROC scores and steering.

## What counts as an explanation here

A neuron-level circuit: a sparse subgraph of named, addressable weights — "L23/N8079" — plus a natural-language description of what each neuron responds to, plus a causal check (ablate the rest, or steer the group, and see the output move). It is partial by construction (the circuit is a top-k under an attribution criterion) but it is a *faithful and complete* partial object in the Marks-et-al sense, and the authors want it to be predictive: the claim is that ablating the complement leaves the answer alone and ablating the circuit destroys it. Unlike an SAE feature, the node identifier refers to one actual parameter of the network, so the explanation can be read back into the weights without a decoder.

## How they judged success

Faithfulness (how much of the full model's logit-difference survives mean-ablating the complement, normalised by the all-ablated baseline) and completeness (how much survives ablating the circuit itself; lower is better), both plotted against circuit size k on 40 held-out SVA pairs per task after fitting on 300 training pairs. Replications with unpaired data (zero baseline) and with zero ablation. On MIB, CMD (the integral of |1 − faithfulness| over circuit size) averaged over three seeds, against EAP, EAP-IG-inputs, EAP-IG-activations, NAP and IFR baselines. Case studies add supervised AUROC of a neuron's attribution against an example-level label, plus steering sweeps.

## What they found

- **MLP activations are much sparser than MLP outputs.** At matched faithfulness and completeness, circuits in the activation basis are roughly two orders of magnitude smaller (factor printed as 100x), and this alone closes most of the gap to the SAE basis under IG. The explanation offered is architectural: the activation basis is privileged by the elementwise nonlinearity, the output basis is not, and the attribution histogram on activations simply has a heavier tail, which is what a greedy top-k needs.
- **RelP closes the rest of the gap and does it in one backward pass.** With RelP on MLP activations, near-perfect faithfulness and completeness arrive at about 200 neurons, and RelP beats IG on MLP outputs, on the residual stream, and slightly on MLP-output SAEs (not on residual-stream SAEs). IG here used ten backward passes.
- **Edges behave the same way.** Using the top 10^3 neurons as a candidate pool (up to 5·10^5 candidate edges per example), RelP with stop-gradients Pareto-dominates both IG-inputs and RelP without stop-grads, reaching above 80 per cent faithfulness at about 10^5 edges — ten per cent of the candidate pool — while keeping completeness low.
- **Unpaired and zero-ablation settings reproduce it**, and the Gemma-2 pair reproduces both the 100x activation-versus-output advantage and rough parity with SAEs, with SAE width (16k versus 65k) making little difference to circuit sparsity.
- **On MIB, RelP is the best or joint-best attribution method**: mean CMD 0.08, tied with EAP (CF) and ahead of EAP-IG-inputs (0.10), EAP-IG-activations (0.16), EAP (mean) 0.15, NAP-IG 0.41, IFR 0.59 and random 0.74; per-task it is best on three of five and second on two. Note the resolution there is heads-and-MLPs, not neurons.
- **The "Texas" case study reproduces a CLT result in a different model and a different basis.** Automatic tracing leaves 257 neurons; 23 of them cluster into the six categories of the original cross-layer-transcoder analysis (capital, state, Dallas, Texas, say-a-capital, say-Austin). Steering each cluster moves the top prediction for five of the six; the "state" cluster is the exception. A single neuron, L23/N8079, described as firing on "is" in capital contexts, flips the top answer from the capital to the state on a majority of examples at a scale in [0, 2].
- **The multilingual-antonym replication fails in an informative way**: no single neuron carries the "antonym" relation, unlike the state-capitals case; language, concept and attribute neurons are found at AUROC cutoffs of 0.9, but the relation itself is distributed.

## Limits and open problems they name

Too many neurons remain in a comprehensive circuit for a human to read directly — the paper calls for clustering methods and better automatic descriptions, and points to their own follow-up for the end-to-end pipeline. The implementation is slow because it makes serial `autograd.grad` calls, though it does not need SAEs in memory. The user-modelling case study is contrived (prefilled infobox fields) and the authors note the model's inference is not stored at a fixed token position, leaving that task open. They also warn that the uplift from sparse dictionaries has simply never been measured against an activation-basis baseline, because the tracers that use dictionaries do not report one.

## What we take from it

- **A control that our own work must adopt.** Any claim that a learned basis is necessary must be run against the pre-nonlinearity activation basis, not the post-projection output. The paper is explicit that a published circuit-tracing method reports only a thresholded-activation ablation in place of the neuron baseline, which means the field's central "neurons don't work" result was never properly tested. Mechanical rule: **every dictionary we benchmark carries a neuron-basis baseline computed on the pre-nonlinearity activation, at the same attribution method, and the comparison is reported at matched circuit size.**
- **A measurement of basis quality that is not reconstruction.** Sparsity of the attribution histogram, not MSE, is what makes a basis usable for a top-k circuit; the activation basis wins because its heavy tail puts mass on few coordinates. This is the natural complement to the testbed entry where a transcoder's reconstruction-quality advantage did not purchase fidelity — here the basis that reconstructs worse buys a *sparser* circuit at equal faithfulness.
- **RelP as a drop-in that costs one backward pass**: freeze the nonlinearities in the backward pass, halve gradients through multiplicative interactions, and the gradient becomes a locally exact attribution. The half rule is what makes attribution conserved layer-by-layer, which is precisely the residual-term discipline a partial decomposition needs.
- **The AUROC-on-attribution trick** — score each node by how well its attribution separates examples with a known example-level label — is a cheap way to name neurons when you have labels but no ground-truth circuit. It is a probe over attributions, not over activations, and it is the sort of measure we could bolt onto any probe suite.
- **A warning about the case study as evidence.** The clusters were grouped manually from 257 automated neurons down to 23 by reading descriptions, and the match to the earlier CLT categories is qualitative; the Texas result is one prompt. That does not undercut the sparsity result, which is measured on held-out pairs, but it does mean the interpretability half of the paper is a demonstration, not a measurement.

## Tags
unit: neuron
form: graph
method: attribution, patching, ablation
eval: ablation, faithfulness, completeness, benchmark
goal: understanding, control/editing, evaluation-of-methods
