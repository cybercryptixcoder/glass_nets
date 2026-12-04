# Where Compression Hurts: Function-Space Sensitivity for Mixed-Precision Neural Network Quantization

- **Key:** arxiv-2612.03270
- **Authors / organisation:** Ravi Dhiman (sole author); IMT School for Advanced Studies Lucca, Lucca, Italy
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.03270
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Choosing a bit width per weight tensor is a combinatorial problem — roughly 3^L assignments, about 10^10 for ResNet-18 and 10^25 for MobileNetV3-Small on the printed count — so the allocation can only be as good as the score that predicts what a candidate compression will cost. The author's question is narrower than the existing literature's: rather than asking whether a layer is "important", take the actual perturbation a quantizer produces and ask how far the network's output moves under it. Three notions that the field conflates get pulled apart — how far the weights moved, how far the task loss moved, and how far the function moved — and each gets its own geometry. The larger goal is the same one our project has: compute a quantity from a pretrained model, before running the intervention, that says which of many candidate interventions will hurt and by how much.

## What they studied

Four ImageNet-pretrained classifiers evaluated on the ten-class Imagenette subset: ResNet-18 and MobileNetV3-Small as the primary CNNs (21 and 54 quantized tensors), MobileNetV2 as an external CNN check (50 tensors in its own count) and DeiT-Tiny as the cross-family transformer check (50 quantized tensors). The unit of analysis is the **layer–action pair** and the **mixed-precision configuration** above it: a candidate assignment of one of three precisions (FP32, INT8, INT4; INT3 and INT2 only in a stress test) to every quantized tensor. The object opened is the weights together with a first-order sensitivity of the logits with respect to them; activations stay full precision and nothing is fine-tuned.

## How they did it

For each layer–action pair the exact quantization displacement is formed as the quantized tensor minus the original, and that direction is pushed through the logit Jacobian with a Jacobian–vector product, giving a tangent logit vector per calibration image; the sensitivity is the mean squared Euclidean norm of those vectors, which is equivalently a quadratic form in the average Jacobian Gram matrix. Each pair is profiled once and cached, so any configuration can be scored by summing its pairs, and the cached tangent vectors also allow an explicit first-order cross-layer interference term. The same machinery is instantiated under a cross-entropy generalized Gauss–Newton output metric and under a directional parameter-Hessian to compare geometries. Two controls separate what the linearization contributes: a scalar baseline that quantizes one layer at a time and sums measured isolated logit or KL costs, and a stronger vector control that stores the exact isolated output-difference vectors and composes them across layers. Predictors are ranked on 125 heterogeneous configurations against four realized damage measures, then solved under an exact parameter-bit budget as a knapsack and the selected configurations re-evaluated on all 3,925 Imagenette validation images. A controlled stress test starts from an all-INT8 ResNet-18 and downgrades the same 45 matched layer subsets to INT4, INT3 or INT2 in 15-subset parameter-mass bands.

## What counts as an explanation here

A surrogate model of a local response, in the narrow technical sense: a quadratic sensitivity of the output to a specific parameter direction, plus an additive and an interference decomposition over it. It is not a description of what any unit means; it is a predictive estimate of how far the function moves, priced in logit space, with an explicitly characterized regime in which the first-order estimate holds. The paper is careful that the metric choice inside the quadratic form is itself a modelling decision, not a consequence of the Jacobian — which is exactly the honesty about geometry our own readouts need.

## How they judged success

Spearman rank correlation between the predicted score and four realized damage targets (teacher–student KL, logit MSE, change in cross-entropy, change in Top-1) over the 125 heterogeneous configurations, uniform anchors excluded; 5,000 paired bootstrap resamples for every predictor-to-predictor difference; severity-stratified and budget-local correlations as controls against "the predictor is only ranking mild against severe"; layer–action agreement between the JVP score and directly measured isolated damage; median cosine alignment and relative error as measures of first-order fidelity at each bit width; and, at the decision level, the KL and logit MSE of the exact-budget allocation re-scored on the full validation set.

## What they found

**The functional score is a very strong ranker inside its regime.** On ResNet-18 the additive functional sensitivity reaches 0.991 for KL and 0.988 for logit MSE, against 0.223/0.237 for weight SSE, 0.623/0.654 for a gradient-square baseline and 0.941/0.940 for the directional block Hessian; the functional-minus-Hessian differences (0.050, 0.048, 0.046) exclude zero for the three function targets but the Top-1 difference of 0.027 has an interval spanning zero, so no Top-1 advantage is claimed. On DeiT-Tiny the additive score reaches 0.946/0.965. At the layer–action level the JVP score tracks directly measured isolated damage at 0.992/0.999 on ResNet-18 and 0.993/0.999 on MobileNetV3-Small.

**Geometry matters, but no geometry wins everywhere.** Euclidean logit geometry beats cross-entropy Gauss–Newton for KL and logit MSE on ResNet-18 (+0.0067 and +0.0148, intervals excluding zero) and on DeiT-Tiny (+0.0256 and +0.0798), while the loss curvature is stronger for Top-1 degradation on ResNet-18 (-0.0146 with an interval below zero); on MobileNetV3-Small every functional-versus-GGN interval crosses zero. On MobileNetV3-Small, where the first-order score is weakest (0.705/0.762), the exact vector control — nonlinear within each isolated layer, composing real output-difference vectors — reaches 0.847/0.846, and the interference-augmented first-order score reaches 0.776/0.802.

**Interference is architecture-dependent and can hurt.** Adding the first-order cross terms helps MobileNetV3-Small (0.705 to 0.776, 0.762 to 0.802), is neutral on ResNet-18 and MobileNetV2, and significantly degrades DeiT-Tiny from 0.946/0.965 to 0.921/0.937 with both intervals below zero. The median departure from additivity is 0.069, 0.140, 0.096 and 0.046 for the four architectures, and the author states plainly that this magnitude does not predict whether interference will help.

**The first-order estimate has a measured validity boundary.** Layer-wise agreement with exact isolated damage falls from 0.990 at INT4 to 0.887 at INT3 to 0.687 at INT2, and median cosine alignment from 0.927 to 0.739 to 0.333. Configuration ranking at INT3 is still strong (0.829 KL, 0.936 logit MSE) while INT2 collapses to 0.343/0.520, and 93.3% of mild and 73.3% of moderate INT3 subsets keep at least half of FP32 Top-1 against 13.3%/60.0%/80.0% zero-Top-1 rates at INT2. Beyond the boundary the exact controls overtake the linearization (direct-vector 0.915 against tangent 0.837 for KL at INT3).

**Ranking and deciding are not the same, and calibration needs very few examples.** At ResNet-18 budget 11 the functional allocation uses fewer bits than the Hessian allocation (10.789 against 10.982) and still cuts KL by 22.3%; on MobileNetV3-Small at budget 10 the globally strongest ranking does not give the best decision — the interference score gives the lowest KL (0.000632 against 0.000663 for the direct-vector score) while direct-KL/CE-GGN gives the lowest logit MSE (0.004485). Rankings saturate at about four calibration images on ResNet-18 (0.978) and change little from 4 to 32 on MobileNetV3-Small (0.699 to 0.705).

## Limits and open problems they name

Weight-only post-training quantization on one 10-class ImageNet subset, three CNNs and one small ViT; activations full precision; no latency or energy measurement; no fine-tuning. The first-order boundary at INT3/INT2 is characterized but not removed. The reverse-over-reverse Hessian baseline could not be evaluated on MobileNetV3-Small because a second derivative through Hardsigmoid is missing in the implementation, and a finite-difference substitute was too unstable across step sizes to use, so CE-GGN stands in as the only loss-curvature comparator there. The JVP profiling is slower than direct isolated profiling on every architecture (194 s against 57 s on ResNet-18), so no speed claim is made; the advantage is analytical, not computational. Bootstrap intervals characterize stability over the sampled configuration set, not over independently trained models.

## What we take from it

A method, a framing, and three rules.

- **Method (the prediction we have been looking for).** This is the folder's first entry where a quantity computed from a frozen model's weights — a cached Jacobian times the actual parameter direction, evaluated on a small calibration set before any intervention is run — forecasts, for a candidate intervention, how far the function will move, and is scored against held-out realized damage and against parameter-space and loss-space baselines. The shape to steal is the plane: layers × actions, profiled once, scored additively forever after.
- **Framing (name the geometry, because the Jacobian does not choose it).** The same perturbation scored under Euclidean logit geometry and under loss curvature gives different rankings, and which one is "right" depends on the target you are preserving. Any weights-derived forecast we publish must say which output metric it takes and report the alternative beside it — here the difference is significant, in both directions, across architectures.
- **Rule (score under budget, not on average).** Global rank correlation does not imply the better constrained decision: on one architecture the top-ranked score loses the decision at one budget, and predictors with near-identical correlations select different bit assignments whose realized KL differ. This is run 1311's regret-beside-correlation rule arriving from a completely different direction, now with a bit budget instead of a candidate set. Every ranking we report ships the decision it buys.
- **Rule (measure your linearization's radius of validity).** The paper does not assert that first-order sensitivity works; it measures where it stops working, with a matched perturbation ladder and an alignment statistic that degrades monotonically. Any local approximation inside our own predictive model — a linearized effect, a Jacobian-based attribution, a first-order probe — should ship the same curve: fidelity against perturbation size, and the point at which an exact-but-expensive control overtakes it.
- **Warning (vector composition is not the same as first-order composition).** A control that is nonlinear inside each piece but additive across pieces outperformed the first-order tangent composition on the architecture where the first-order score was weakest — so "we preserved the direction" and "we linearized" are separable claims, and a result that looks like evidence for one may be evidence for the other.

## Tags

unit: layer | weights | whole-model
form: replacement-model | description
method: weight-analysis | decomposition | ablation | other
eval: prediction/simulation | ablation | downstream-task | evaluation-of-methods
goal: understanding | evaluation-of-methods
