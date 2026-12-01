# IBCircuit: Towards Holistic Circuit Discovery with Information Bottleneck

- **Key:** arxiv-2602.22581
- **Authors / organisation:** Tian Bian, Yifan Niu (equal contribution), Chaohao Yuan, Chengzhi Piao, Bingzhe Wu, Long-Kai Huang, Yu Rong, Tingyang Xu, Hong Cheng, Jia Li; CUHK, DAMO Academy (Alibaba Group), HKUST (Guangzhou), HKBU, Shenzhen University, Tencent, Hupan Lab
- **Date:** 2026-02-26
- **Link:** https://arxiv.org/abs/2602.22581
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Circuit discovery — finding the subgraph of attention heads and MLPs responsible for a task — has almost always been done by patching against a corruption the experimenter builds for that task: swap the names, flip the year prefix, overwrite with the mean. Two problems follow. The corruption is a design decision that smuggles in an assumption about what the irrelevant information is, and it has to be re-invented for every new behaviour. The authors want a discovery procedure that trains one continuous mask over the whole graph against the model's own clean output, so the circuit falls out of an optimisation rather than out of a hand-built counterfactual. Their framing is the Information Bottleneck: the circuit should carry as much information about the task's answer as possible while receiving as little as possible about the rest of the model.

## What they studied

GPT-2 small, and GPT-2 XL (1.5B) for the scaling arm. Two tasks with published reference circuits: Indirect Object Identification (the classic IOI prompt family) and Greater-Than (predict a two-digit end year larger than the start year). The unit of analysis is two-layered: **attention heads as nodes**, and **residual-stream edges** from source nodes (embeddings, head outputs, MLP outputs) to target nodes (Q/K/V inputs, MLP inputs), in the ACDC style.

## How they did it

Every head (or every edge) gets a sigmoid-gated weight between zero and one. The activation is replaced by a convex mix: the gated weight times the real activation plus one minus that weight times Gaussian noise whose mean and variance are computed from the batch's own activations. Weights near one let the true signal through; weights near zero substitute noise drawn from the same distribution, so the substitute stays on-manifold instead of going off-distribution the way a hand-built corruption does. The whole model is then trained end-to-end on two terms — a KL term pulling the noised model's output back onto the clean model's output, plus the KL between the mask posterior and its Gaussian prior, which is what pays for keeping any component alive. Because the second term is a distance to a prior over the masks rather than a count of them, the pressure toward sparsity is smooth and every weight is optimised simultaneously by gradient flow through the graph, instead of the sequential prune-and-score loop of ACDC. After training, a threshold is set adaptively so that at most a chosen number of heads or edges survive, and that surviving set is the circuit. Baselines are Subnetwork Probing, ACDC and Attribution Patching for nodes, ACDC and Edge Attribution Patching for edges; the variants ablate the KL term, the mutual-information term, hard-concrete masking in place of the Gaussian noise, and the whole information objective in place of a plain sparsity penalty.

## What counts as an explanation here

A **selected subgraph with a continuous importance score attached to every candidate component** — a mask, not a text description. It is deliberately partial: nothing here says what a head computes, only how much information flow through it is needed to keep the clean output. The claim it supports is minimality-with-faithfulness at a chosen sparsity, and the ROC-over-canonical-circuit comparison is the one predictive use — given a threshold, it predicts which heads the literature says matter.

## How they judged success

Four questions, four measures. Recovery: recast discovery as binary classification of components against the canonical circuit, sweep the node budget from 10% to 100% in 10% steps, and compare the Pareto frontier of true-positive rate against false-positive rate (plotted as ROC). Faithfulness and minimality: Logit Difference and Greater Probability for task accuracy, KL divergence to the clean model for fidelity, each plotted against node count and against edge count, with ablation of excluded nodes done by patching in activations drawn from their own corrupted dataset. Necessity of each loss term: the w/o-MI, only-MI, hard-mask and sparsity-objective variants. Scalability: GPT-2 XL with edge budgets from 30k to 70k out of 2,235,025 total edges, against EAP and EAP-IG.

## What they found

Node recovery beats the baselines on IOI but **loses to ACDC on Greater-Than**; the authors attribute this to Greater-Than having no single correct answer token, so the KL supervision is broader. On IOI, IBCircuit keeps a large Logit Difference (around 4, in their wording) even past 90 nodes where other methods edge ahead — a flat region, not a win. Edge selection is more uniform: they report better Logit Difference and lower KL than ACDC and EAP across budgets on both tasks, and on Greater-Than they claim Greater Probability above 50% with KL below 0.15 at very sparse edge counts. Dropping the KL term costs a little; dropping the information term costs a lot. Hard-concrete masking beats their Gaussian noise only below roughly 45 nodes, where every method's KL is bad anyway; the plain sparsity objective is competitive only below roughly 20 nodes. On GPT-2 XL they say performance is comparable to EAP and the logit difference better in the 30k-to-70k band (approximately 97%–98.5% of all edges). Larger sparsity coefficient yields sparser circuits at a higher KL, which they present as the intended trade rather than a flaw.

## Limits and open problems they name

The Greater-Than node result is a stated loss. The sparsity coefficient exposes a genuine faithfulness-versus-size trade with no automatic setting. They concede that the value of extremely small circuits is questionable because the KL blows up there, so the low-node regime where their method loses is discounted — a defensible but convenient choice of where to look. They do not name as a limitation what is most visible to an outside reader: **no number in the main text is a table.** Every quantitative claim is read off a figure; the edge-budget advantage on GPT-2 XL sits in a band where 97% to 98.5% of edges are kept, which is not a minimal circuit by most standards, and the "minimal" framing is carried by figures whose axes we cannot check against a printed table.

## What we take from it

- **Method (adopt): noise drawn from the batch's own activation statistics as the intervention's default corruption, made differentiable through a gate.** The unit of account is a component-wise information gate trained against the clean output, which is the cheapest way we have seen to run a whole-graph necessity sweep without committing to a hand-built counterfactual — and it is a natural baseline for our own score-based circuits, one that a corruption-based method has to beat on the same budget.
- **Measure (adopt): faithfulness as KL to the unmodified model, plotted against budget, with task accuracy on the same axis.** This is two curves, not one, and it separates "the circuit is small and accurate" from "the circuit is a different model that happens to agree on this task". Run 1125's steering-at-a-distortion-price and run 1132's reconstruction-versus-transmission split are the same demand; here it is the primary axis.
- **Warning: a figure-only results section cannot be audited, and a small-circuit loss discounted because all methods are bad there is a selection on the outcome.** When we write up our own circuits we print the table, and when our method loses at a budget we report the loss at that budget.
- **Warning: "minimal" means whatever budget the authors plotted.** A 70k-edge circuit at 98.5% of kept edges is a fine result about the training dynamics and a poor claim about a mechanism; the word should not travel from one to the other.
- **Framing (useful): the circuit as an information gate is explicitly non-predictive.** Nothing in the mask predicts a new prompt's response to a new intervention; it only ranks components under one task distribution. That is exactly the gap run 1132 left open, and this paper closes none of it.

## Tags

unit: circuit
form: dictionary
method: decomposition | ablation | other
eval: ablation | faithfulness | completeness | downstream-task
goal: understanding | evaluation-of-methods
