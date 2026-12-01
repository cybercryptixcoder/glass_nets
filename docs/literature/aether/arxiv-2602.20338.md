# Emergent Manifold Separability during Reasoning in Large Language Models

- **Key:** arxiv-2602.20338
- **Authors / organisation:** Chanwoo Chun, Alexandre Polo (equal contribution), SueYeon Chung; Department of Physics, Harvard University, with the Center for Data Science at NYU and the Kempner Institute and Flatiron Institute (Chung)
- **Date:** 2026-02-23 (v1) / 2026-05-08 (v2, the build read)
- **Link:** https://arxiv.org/abs/2602.20338
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why
Chain-of-thought prompting is known to help models with compositional problems, but almost all mechanistic work on reasoning looks at either the text the model writes or the layerwise geometry of a single forward pass. Almost nothing measures how the geometry of the residual stream changes from token to token while the model reasons. The authors want a quantity that says whether a concept is *currently usable by a linear readout* — not merely present somewhere in the activations — and they want it without training anything. They borrow Manifold Capacity Theory from computational neuroscience, where it was built to explain how visual cortex untangles object manifolds, and apply it along the time axis of a chain of thought. The larger goal is to separate real internal computation from post-hoc narration, and to give the field a geometric signature of "this step is happening now".

## What they studied
Two compositional tasks that share the same abstract tree shape: a parametric Boolean logic tree (height 5, 31 internal nodes, 256 balanced expressions, every node labelled with a stable ID and solved in a fixed order), and a natural-language eligibility task where the model must extract age/income/credit/savings facts from an applicant paragraph, compare each to a threshold, and combine decisions through a fixed seven-node tree. Primary model Ministral 3 8B Reasoning; replication on Qwen2.5-14B-Instruct and gpt-oss-20b (Boolean) and Qwen2.5-7B-Instruct (eligibility, unstructured variant). Unit of analysis: **the residual-stream activation at a fixed "structural anchor" token, pooled across 256 items, grouped by one node's ground-truth label** — the object measured is a pair of point clouds (True/False), i.e. two concept manifolds at a given layer and a given token.

## How they did it
1. Prompt every task in a rigid Markdown template so that each step has deterministic short marker strings (node header, `* Logic:`, `* Result:`, criterion headers, `C1:`, `Final:`), then define the *anchor* as the final token of a marker. Anchors give the same phase position across items that generate different token counts.
2. At temperature 0 with eager attention, cache activations at every anchor and layer, take the post-MLP residual stream, and group the 256 items by the ground-truth label of one chosen node.
3. Compute manifold capacity `alpha = 2 / N*`, where `N*` is the mean squared norm of the Euclidean projection of a standard Gaussian vector onto the cone spanned by the signed point cloud — the minimal random-subspace dimension in which the two manifolds are linearly separable. No free parameters, no regularisation, no train/test split.
4. As a companion, fit two linear classifiers (hard-margin SVM, logistic regression) on the same activations at the same anchors, and keep the SVM's max-margin normal as a "direction of separation".
5. Trace capacity against token position, aligned either at the moment a node is solved or the moment it is recalled by its parent. Repeat over a full layer-by-token grid to see *which layers* expand and which compress.
6. Ablate the textual route: a "silent" variant where the parent's Logic line does not spell out the children's truth values, and a stronger masked variant where the entire Logic expression is replaced by a fixed-length run of asterisks.
7. Measure pairwise cosines between the max-margin normals across nodes, and correlate attention mass from the computing token to each earlier node's result with that node's capacity at the same moment.

## What counts as an explanation here
A **geometric state variable per concept per token per layer**: capacity `alpha`, a scalar saying how linearly separable that concept's two manifolds are at that point in the computation. It is explicitly not a mechanism and not a circuit — no component is identified as doing anything — it is a *measurement of readiness* that is meant to predict when a concept is being consumed. The companion pieces are directions of separation (normal vectors of the separating hyperplanes) and the claim that a concept's direction is not conserved across nodes but the left-child and right-child *roles* are. Partial by construction: it says a variable is or is not linearly exposed, nothing about what reads it.

## How they judged success
Internal consistency across three models and two task families; the divergence between capacity and probe accuracy on the same features (both trained and parameter-free); a silenced-text manipulation intended to remove the trivial explanation that the pulse is just the model preparing to emit a token; the correlation between attention mass and source-node capacity; task accuracy as a validity guard so that traces being analysed are mostly correct. No ablations of the capacity statistic itself, no permutation null, no seed variation, no confidence intervals — the evidence is qualitative pattern matching across figures, with a single raw correlation coefficient printed.

## What they found
- Capacity for a given node is a **pulse**: it rises sharply at the anchors immediately before the answer token is generated, then decays back to baseline. It rises again, to a smaller degree, when the parent recalls that node.
- Trained probes on the same features stay above 90 % for the next two node computations while capacity is already back near baseline — the authors name the gap **retention versus readiness**.
- Intrinsic dimension (TwoNN) and participation ratio both sit around 10 throughout the chain of thought, which the authors read as the residual stream being kept deliberately low-dimensional.
- Layer-by-token: the capacity rise starts in middle layers (13–15) at the header and logic anchors and propagates to all layers at the result anchor; afterwards the middle layers suppress the previous node's capacity while early layers keep it as context and deeper layers (16–32) lose it.
- Silence and masking manipulations preserve the recall pulse, which is the authors' main evidence that the pulse is computational rather than an emission artefact.
- Directions: while a node is being solved, each node occupies its own direction (mostly orthogonal, except leaves); at the result token everything collapses onto one True/False direction; recall directions are strongly conserved by left-child versus right-child role with the two roles slightly anti-aligned; solve and recall directions for the same node are mostly orthogonal.
- Attention from the computing token to a child's result correlates with that child's capacity at the same moment, `r = 0.723` for direct children.
- Behavioural control: Ministral gets 251/256 all-node and 254/256 final accuracy on height-5 Boolean trees with CoT, against 59 % final accuracy without CoT.

## Limits and open problems they name
Deepest analyses (spatiotemporal, hyperplane directions, attention) rest only on the symbolic Boolean task; the natural-language task and the extra models replicate the pulse but nothing beyond it. All models are small-to-medium; the extension to 70B+ or to open-ended reasoning (competition math, program synthesis) is untested. The whole framework assumes the model mainly computes through linear separability, so non-linear computation would be invisible to the metric. The authors do not address that the fixed-tree, fixed-order prompt is itself an unusual regime, that node capacity is confounded with node accuracy near the root (they show lower capacity at lower tree depth where accuracy is lower), or that the pulse could be a *formatting* artefact of the template rather than a reasoning artefact.

## What we take from it
- **A measure to adopt.** Capacity is the cheapest predictive state variable this survey has met: no fitting, no split, no regularisation, computable per token per layer, and it *moves with the computation* rather than with the information. For our white-box model, this is a candidate output of the surrogate — "is concept X exposed at token t, layer l" — and it costs one projection expectation instead of training a probe.
- **A framing that resolves a long-standing folder confusion.** Runs across this folder have repeatedly found things "decodable but not used"; this paper gives the natural split: a trained readout measures *retention*, capacity measures *readiness*. Any probe result we report should be accompanied by a readiness measurement at the same anchor, and a high probe with low capacity should be written as archived, not as live.
- **A direction-conservation template.** Roles are conserved while instances are not. (The criterion is "mostly orthogonal" versus "highly conserved" in their Figures S.14-S.15 — no cosine thresholds are printed, so read as pattern, not threshold.) If our account of a computation names directions, the honest form is a direction *per role in the computation* (left operand, right operand, answer) validated by cross-node cosine, and separate directions per instance must be shown not to be a single shared one.
- **Warning: this is a pattern, not a significance claim.** Every finding is visual; the only number is one correlation coefficient. If we use capacity, we should pair it with a permutation null on shuffled labels and report the peak height relative to that null, which the paper does not.

## Tags
unit: layer | feature
form: probe | description
method: probing | other
eval: prediction/simulation | downstream-task
goal: understanding
