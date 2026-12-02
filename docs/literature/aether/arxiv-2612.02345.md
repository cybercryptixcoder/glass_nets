# Geodesic Tensor Diffusion for Estimation of the Local Riemannian Metric in Machine Learning

- **Key:** arxiv-2612.02345
- **Authors / organisation:** Alexandre Luis Magalhães Levada (Federal University of São Carlos, Brazil; CNPq grant 301432/2025-2)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02345
- **Kind:** paper
- **Read from:** full text (arXiv v1 HTML, the only build, CC BY 4.0; abstract, S1 Introduction, S2.1-S2.4 with the key idea and the kernel constants, S3.1-S3.10 with Algorithm 1, Listing 1, the cost table and the parameter table read cell by cell, S4.1-S4.4 with Theorems 1-3 and the circle proof idea, S5.1-S5.9 with Tables 4, 5, 6 and 7 read cell by cell, S6, S7 Conclusions, the Funding and Code-availability blocks, and Appendices A (geometric background, Proposition 4, Lemma 5, Proposition 6, Lemma 7), B (Proposition 9, Corollary 10, Theorem 11), C (proof of Theorem 1 and the unnormalized expansion of Remark 1), D (proof of Theorem 2, Corollary 12, Remark 2, Proposition 13), E (Lemmas 14-15, Theorem 16, proof of Theorem 3) and F (bandwidths, self-consistent dimension rule, noise and boundaries); References read as structure only. No value is taken from a plotted point - Figures 1-17 are used only through their captions and the restating prose)
- **Relevance to us:** 2 (useful)

## What they wanted, and why
Almost every method that decides which data points are near each other starts from the Euclidean distance, and on
folded, curved or unevenly sampled data that distance is the wrong ruler: two points on adjacent layers of a roll can
be close in the ambient space and far apart along the data. The object that fixes this is the local Riemannian metric
tensor, a small matrix at every sample that says how long a short displacement is and what angle two displacements
form. Existing estimators (local PCA on Euclidean neighbourhoods, inverse local covariance, graph–Laplacian-based
metrics) have three practical defects: Euclidean neighbourhoods jump across folds, the estimate mixes in the sampling
density, and the covariance has arbitrary units and drifts with the neighbour count. The goal is an estimator that is
faithful *locally* at every sample rather than a global embedding, cheap enough to run in ambient dimension 1024, and
with guarantees that say how far it is from the truth. It is a step toward having a principled local geometry available
for nearest-neighbour search, graph weights and the analysis of learned embeddings.

## What they studied
Point clouds on a smooth embedded manifold: seven synthetic manifolds with exact tangent spaces (circle, sphere with
uniform and von Mises–Fisher density, torus, ellipsoid, two Swiss rolls, spheres in higher ambient space, a spherical
cap), two image manifolds built by rotating and rescaling a 32×32 natural-image crop in ambient dimension 1024, the 8×8
handwritten digits, and a graph study over two interleaved Swiss rolls, COIL-20, digits, a 3000-image MNIST sample, wine
and iris. The unit of analysis is the **per-sample D×D tensor** — its tangent eigenspace, its spectrum, and the local
intrinsic dimension read off that spectrum. No neural network weights are inspected; in one closing remark the authors
suggest the same instrument could be applied to the activations or latent codes of a network.

## How they did it
Build a symmetric k-nearest-neighbour graph with Euclidean edge lengths. From each sample run Dijkstra's algorithm and
stop when the frontier passes a kernel radius h, which gives the neighbourhood believed to lie on the manifold — a
step across a fold has a long along-graph path even when the straight-line distance is short. Weight each neighbour by a
compactly supported kernel (1−t)₊ of squared graph distance over h², compute degrees as the sum of those weights, and
turn the weights into one-step transition probabilities by dividing each by the *target's* degree before renormalising
(the α = 1 convention from diffusion maps). The second moment of that random step, divided by a kernel constant, is the
tensor; it is stored only in factored form, as a neighbour-by-ambient-dimension matrix whose Gram matrix is the tensor,
so no D×D dense product is ever formed. A rank-d SVD of that factor yields the tangent basis, the metric and the local
dimension. A centred variant subtracts the mean step before taking the second moment. The same construction run on the
coordinates of an embedding, with weights computed on the original data, returns the cometric of the map, whose inverse
is the metric that undoes the embedding's distortion. Theory comes from splitting the error three ways — graph
distance error, finite-sample fluctuation, and a bias computed by Taylor-expanding the displacement, integrating against
the isotropic kernel in normal coordinates, and using the Gauss equation — and the experiments check each predicted
constant against a fit.

## What counts as an explanation here
A **local geometric object with an explicit error decomposition**: at every sample a rank-d tensor, its tangent basis,
and an intrinsic dimension, plus a closed-form expression for the leading error term in terms of the second fundamental
form, the mean curvature vector, its covariant derivative, and scalar curvature. The explanation is meant to be
predictive — the theorem says the tensor is the true projector plus h² times a named curvature tensor plus lower order —
and the paper insists on it by fitting the predicted coefficients rather than merely reporting that the estimates look
right. It is a statement about the *data manifold*, not about how any model computes; nothing here explains a network
feature.

## How they judged success
Tangent error as the sine of the largest principal angle between the estimated tangent projector and the true one;
metric error as the operator norm of the tensor difference; the tangent, normal and mixed blocks of the tensor averaged
separately against the closed-form predictions of Theorem 2; the fraction of samples on which the 1/2 eigenvalue
threshold returns the true dimension; and downstream, tangent-distance nearest-neighbour error on digits and AUC / ARI /
layout accuracy for graphs reweighted by Riemannian edge lengths. Baselines and controls are carefully matched:
local PCA at the same average neighbourhood size and at fixed k, an ablation with Euclidean instead of graph distances
holding the normalisation fixed, an ablation without density normalisation, the centred variant, exact geodesic
distances instead of graph distances, five replicates on synthetic manifolds, three on image manifolds, and a
length-stratified AUC that recomputes the edge-length detector *within* quintiles of Euclidean length so that the
measure isolates what the tensor adds through direction rather than through scale. Noise is injected at known standard
deviation and a closed-form normal-eigenvalue prediction is checked against it.

## What they found
The bias coefficients match to within a few percent: fitted tangent and normal slopes of −0.141 and 0.106 against
theory's −0.143 and 0.107 on the circle, and −0.181 and 0.245 against −0.194 and 0.25 on the sphere, at n = 20,000.
The least obvious prediction — that the tangent-plane tilt is governed by how the mean curvature varies, and vanishes
at the torus meridian angles where that variation does — is confirmed with correlations of 0.997 and 0.983 on signals
of order 1e-2. Density normalisation is not cosmetic: on a circle whose densest region has 19 times more points, the
unnormalised estimator's contamination term grows with slope 1.85 in h against a predicted 2, and on the sphere its
mean tangent error grows from 0.016 to 0.115 as the bandwidth goes from 0.2 to 0.6 while the normalised estimator stays
between 0.006 and 0.015. Past the layer gap on a tight Swiss roll the Euclidean ablation's metric error jumps from 0.07
to 0.43, its dimension rule fails at 47 percent of samples, and the graph version's tangent error stays between 0.008
and 0.013. Convergence slopes are −0.36 and −0.37 against the predicted one third. On eight synthetic manifolds the
centred variant is best at matched neighbourhood size on seven, beating local PCA by 20–36 percent for intrinsic
dimension at most 2, and its gain over the uncentred tensor grows with mean curvature — a factor of 1.7 on the sphere,
3.2 on the 3-sphere and 9.4 on the 5-sphere, where the uncentred tensor simply fails. On a 1024-dimensional image
manifold the centred tensor cuts local PCA's error by 33 percent under uniform sampling and 56 percent under
non-uniform. Tangent-distance 1-NN on digits falls from 1.67 percent to 1.11 percent with dimension 2 and 0.91 percent
with dimension 8. But the paper's own negatives are equally clear: on the sphere in low dimension, local PCA with equal
neighbour count is about 30 percent more accurate on tangent error; the dimension rule fails entirely on the 5-sphere
and on digits because the tangent eigenvalues spread between 0.48 and 0.78; and with ambient noise the graph is the
fragile part — at ambient dimension 20 and noise 0.02 the tangent error reaches 0.41 against 0.10 for the Euclidean
ablation, because every edge is inflated and the neighbourhood shrinks from 238 points to 36.

## Limits and open problems they name
The analysis assumes noise-free samples on a compact manifold without boundary; near a boundary odd moments stop
vanishing and a first-order drift appears. Ambient noise in high dimension breaks the graph distances first, and the
paper recommends denoising or falling back to the Euclidean kernel there unless the data are folded. The dimension rule
needs many samples once the intrinsic dimension is around five. Graph distances uniformly contract the tensor scale by
1–1.5 percent at the recommended neighbour counts, which they treat as a residual rather than a solved bias. Explicit
open directions: noise-robust graph geodesics, adaptive bandwidths with guarantees, manifolds with boundary, bias
correction by extrapolation in the bandwidth, and GPU implementations. Also unmeasured: what the tensors do as a
geometric prior for supervised metric learning (named as future work), and any behaviour of the estimator on network
activations (only suggested in the closing section).

## What we take from it
A **method and a measure**, plus two warnings that bear directly on any probe built from local neighbourhoods.

1. **The density normaliser is part of the estimator.** The whole difference between a tensor that tracks the manifold
   and one that tracks the sampling is one division by the target's kernel degree. Their ablation quantifies the unnormalised contamination at
   the same order as the geometric signal, and the recovery is a division by a quantity the pipeline already computes.
2. **The graph is the most noise-sensitive component, and its damage is a uniform scale contraction.** Their noise
   experiment shows the failure is not a rotation but a shrinkage of neighbourhood size and tensor scale, which is
   exactly the kind of failure that a score based on *direction* cannot see. Our own neighbourhood-based instruments
   should report the neighbourhood size actually achieved beside the estimate.
3. **A claimed improvement needs a matched-neighbourhood baseline, and the paper shows its own method losing when the
   budget is matched honestly** (local PCA wins tangent error on the sphere at about four times fewer neighbours).
4. **A predicted constant is a stronger claim than a good score.** They fit the coefficient the theorem predicts rather
   than reporting that the estimates are accurate, and that is what turns a working algorithm into a checked one.

Also directly usable: the **length-stratified AUC** — computing a detector's AUC within quintiles of the covariate it
is confounded with — is an instrument for the recurring problem of a readout that improves only because it is also
rescaling everything.

## Tags
unit: direction | layer
form: direction
method: other
eval: benchmark | downstream-task
goal: understanding | science | evaluation-of-methods
