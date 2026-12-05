# A unified pairwise distribution matching framework for graph domain adaptation under structure shift

- **Key:** arxiv-2612.06033
- **Authors / organisation:** Huiyun Noh, Wooseok Ha; Department of Mathematical Sciences, KAIST
- **Date:** 2026-12-03
- **Link:** https://arxiv.org/abs/2612.06033
- **Kind:** paper
- **Read from:** full text (HTML v1; abstract, S1-S7, Tables 1-6 read cell by cell, Appendices A, B, C.1-C.6, D opening, E, F opening, reference list as entries; no plotted value read)
- **Relevance to us:** 2 (useful)

## What they wanted, and why

When the same kind of object is measured in two environments, aligning class-averaged appearance is not enough: the relations the object has with its neighbours can differ between environments even after every class looks the same, and then a predictor trained in the source environment goes wrong for a reason no feature alignment addresses. For a graph of papers, users or particles, that residual difference is exactly a change in how likely two items are to be connected given their classes. Two recent lines of work tried to repair it by re-weighting source edges or by matching a confusion matrix over predicted class pairs, and their connection was folklore rather than stated. The authors want the missing general principle: one statistical statement about pairwise distributions from which the existing fixes drop out as special cases, plus a stricter estimator built from the same principle, and finite-sample guarantees that say how many nodes and edges a practitioner needs before any of it is trustworthy.

## What they studied

Two graphs of the same kind drawn from a block model: nodes carry a class and a feature vector, and a connection between two nodes is drawn from a probability that depends only on their two classes. The source graph is labelled; the target graph is not. The unit of analysis is the model's whole connection table — one probability for each ordered pair of classes — and the estimator produced for it is a matrix of per-pair re-weighting factors. What may change between the two environments is the class prior and the connection table; what is assumed to stay fixed is the feature distribution inside a class. Real data are two citation networks with six topics (ACM, DBLP) and two Twitch region networks with binary labels; the simulation is the block model itself with Gaussian features, binary and three-class versions, and graphs between three and fifteen thousand nodes.

## How they did it

They first write down an identity: if the feature law inside each class is the same in both environments, then the target's joint distribution over a connected pair of predictions equals a mixture over classes of the source's joint distribution, with one free weight per class pair, constrained to a normalised non-negative simplex. Recovering those weights is therefore a distribution-matching problem, and the weights are unique whenever the per-class feature distributions are linearly independent and every class pair appears among source edges — a fact they prove, not assume. They then observe that the older hard-prediction method is what this identity collapses to when the "representation" is the argmax class, i.e. a moment equation on pairwise confusion counts, and that an even earlier re-weighting scheme is its no-label-shift special case. Their own estimator keeps the calibrated probability vector instead and maximises the edge-conditioned log-likelihood over observed target edges only, solves that concave objective by exponentiated gradient under a simplex re-parameterisation, and turns the estimated weights into an adjusted source graph by the thinning/re-injection rule so that any downstream graph learner can then be trained on it without knowing the correction happened. Before any of that, in the real-data pipeline, the features are first pushed together with a kernel discrepancy penalty, and the label-prior part is estimated with a standard maximum-likelihood label-shift method, because the weight matrix is a product of three things — the structure ratio, two label-shift factors and the ratio of edge densities — and has to be divided back out to isolate the structure ratio. The probabilities come from a source classifier recalibrated on a held-out source split, and the simulation deliberately regenerates separate source graphs for training and for calibration.

## What counts as an explanation here

A parameter matrix rather than an account of any mechanism — the model says nothing about the interior of a class, only about how the classes relate. The explanation is statistical rather than mechanistic, and its completeness is conditional: given fixed per-class feature laws it is the whole of the structural difference, but the paper states that condition as an assumption and never tests it on the real data. It is directly actionable, since the ratio feeds a resampling rule (thin the source edges where the ratio is below one, add Bernoulli edges where it is above) that produces a source graph whose connection statistics match the target's. Of the model's internals nothing is explained: the classifier that supplies the probabilities is a fixed black box, its calibration measured but not understood.

## How they judged success

Simulation: the error between the estimated weights and the true weights, swept across target connection settings and graph sizes. Real data: target-domain node-classification accuracy of four published graph adaptation backbones, each combined with no structure correction, with the older hard-prediction correction, with the older re-weighting scheme, and with the new likelihood-based correction. Five trials per cell, mean and spread reported, best per row marked. Theory: two finite-sample bounds high-probability, holding over node pairs and observed edges, one for each estimator, plus a separate bias bound for a miscalibrated predictor and an argument that both estimators attain a parametric rate in sparse graphs. The calibration provider is checked by a controlled ablation that is one of the entry's sharper results.

## What they found

The likelihood-based estimator is the more stable of the two on the simulation, is clearly better when the target's within-class connection probability is low — where the hard-prediction estimator visibly degrades — and keeps improving with graph size while the hard estimator plateaus. On the citation networks it is the best of the four choices in a slim majority of the directed comparisons, the hard estimator takes the rest, and both beat no correction and the re-weighting scheme everywhere; on Twitch the corrections all sit inside a band of roughly one accuracy point, and on the airport graph the gains over no correction are large and the two estimators trade places depending on which pair of domains is adapted. Its error decomposes into a finite-sample part that shrinks as one over the root of nodes plus one over the root of effective edges, and a calibration part proportional to a measured miscalibration index. The calibration ablation is the cleanest evidence in the paper — the same estimator with the recalibration stage removed loses about four tenths of its error to the hard-prediction baseline in the harsher settings and becomes clearly the worst of the three there, so an apparently small preprocessing step carries a large share of the accuracy. Correcting the class prior jointly with the structure shifts every cell upward, and there the likelihood estimator wins every backbone.

## Limits and open problems they name

Every guarantee lives inside the block model, which has no degree heterogeneity and no richer dependence than class pairs; the authors call the extension such a model a separate and important problem. The pipeline is assumed to have already removed feature shift, and no guarantee is given for the two stages composed. Estimating the structure parameters is not the same as guaranteeing the downstream predictor, and they say so plainly — the chain from a good weight estimate to a sharp accuracy bound is not closed. The class-conditional feature independence and the assumption that every class pair is seen among edges are both load-bearing: their own uniqueness result says the weights cannot be identified when a class pair never co-occurs with an edge. Nothing below the class level is discussed, so no claim about directional or feature-level structure appears anywhere.

## What we take from it

Two reusable pieces. First, a diagnosis checklist for any "the same model, a second setting" claim of ours: ask whether the disagreement lives in the per-class marginals or in the relations between items, and if a relation-level ratio is estimated, report it per pair rather than as an average. Second, a hard demonstration of why calibration is not bookkeeping: the entire consistency of a likelihood estimator rode on a recalibration stage, and removing it broke the guarantee and the numbers at once, so any likelihood we maximise over a reader's outputs must carry a measured calibration index beside it. Also worth keeping: the arc from a moment estimator to its likelihood version is the same arc from hard class decisions to soft probabilities, and the paper shows the soft version is only better when the soft outputs are actually calibrated — an uncalibrated likelihood is worse than the moment baseline.

## Tags

unit: whole-model
form: description
method: other
eval: ablation | downstream-task | prediction/simulation
goal: understanding
