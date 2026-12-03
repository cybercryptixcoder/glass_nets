# Family-Conditioned Hidden Markov Models for Cross-Architecture Out-of-Distribution Monitoring

- **Key:** arxiv-2612.03863
- **Authors / organisation:** Hrishikesh Karmarkar, Mohammad Afzal, Sayantan Saha; TCS Research, Pune, India
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.03863
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why
Runtime monitors that read a network's internal activations usually have to be rebuilt and recalibrated for every deployed model; the authors set out to fit one monitor for a whole family of architecturally related networks and share it. Their hope is that networks sharing a design motif produce similar internal behaviour, so a monitor learned on some members will carry over to a sibling it never saw. The underlying stake is deployability: one calibration instead of one per model. They also want a monitor that returns an OOD score rather than a bare verdict. This is a reliability instrument, not an attempt to explain what a network computes — but it is built on the claim that internal activation statistics are comparable across models, which is the sort of claim our own cross-model comparisons rest on.

## What they studied
Thirteen trained image classifiers in three structural families: five shallow CNNs (four or three monitored layers) trained on MNIST or Fashion-MNIST, five ResNet-style networks (seven to thirteen layers) trained on CIFAR-10, and three Vision Transformers (six or eight blocks) trained on CIFAR-10. The unit of analysis is the **layer's activation vector** for a given input, aggregated into relative-depth stages — not individual neurons or features, though the distance is taken in the full activation space. OOD sets are split near and far following the OpenOOD convention.

## How they did it
For each monitored layer the training activations are clustered (k set to the number of samples divided by twenty), a shrunk covariance is fitted per cluster, and each training activation gets a Mahalanobis distance to its cluster centroid and a threshold at the ninety-fifth percentile of those distances. At inference an input gets one outlier score per layer: its distance divided by the threshold of the nearest cluster. Layers are then assigned to six stages by relative depth, and within a stage the z-scored layer scores are aggregated by **maximum** — the agents say the point is that the most anomalous layer decides the stage rather than being diluted by well-behaved ones. A correction subtracts the expected maximum of that many standard normals, because a maximum over more layers is larger for purely statistical reasons; they call this the arity correction. The stage score is then binned into one of six tail-dense severity bins, so each input becomes a six-symbol sequence, and one hidden Markov model per family is fitted to the pooled sequences by Baum–Welch with random restarts. A threshold at the ninety-ninth percentile of pooled in-distribution negative log-likelihoods defines the decision. The splits are disjoint: pipeline fitting, HMM fitting, threshold calibration and final evaluation each draw their own samples, and no OOD data enters the threshold. Generalisation to an unseen architecture is tested by leave-one-network-out: the evaluated network contributes nothing to either the HMM fit or the threshold.

## What counts as an explanation here
Nothing in the explanatory sense. The artefact is a **monitor** — a scalar OOD score per input produced from a learned sequence model over binned internal activations. It is a control device, deliberately not a description of computation; the only claim about internals is a statistical alignment claim, that within-family networks have more similar mean stage-score profiles than cross-family ones. It is partial by design. The one predictive element is that the score is computed for an input before any ground-truth OOD label exists.

## How they judged success
AUROC, AUPR, and false-positive rate at the operating point where true-positive rate reaches ninety-five percent; near- and far-OOD sets per family. Baselines are Lee et al.'s Mahalanobis detector — both single-layer and combined-layer — and Henzinger et al.'s outside-the-box monitor, each fitted per network. The alignment hypothesis is measured by a normalised absolute difference of mean stage scores, diff/std, over within-family and cross-family network pairs. Generalisation is the gap between pooled-inclusive and leave-one-network-out AUROC, with the maximum gap over all three metrics reported alongside.

## What they found
Within-family mean diff/std is 0.135 against 0.710 across families, about five and a quarter times larger, and every within-family group mean sits below every cross-family group mean. On detection the family HMM reaches 0.990 on KMNIST, 0.989 on EMNIST, 0.988 on grayscale CIFAR-10 and 0.994 on noise for the shallow family; 0.924 on SVHN and 0.642 on CIFAR-100 for ResNet; 0.846 on SVHN and 0.600 on CIFAR-100 for the ViTs. The agents state plainly that combined-layer Mahalanobis, a per-network baseline, beats the family monitor on six of the eight combinations, and that its advantage is sharing a single fit, not better detection. Leave-one-network-out AUROC differs from pooled-inclusive by at most 0.0095 and as little as 0.0001, with six of eight combinations slightly *better* out of the loop. But the operating-point metric moves far more on the hard near-OOD rows: ResNet/CIFAR-100 shows a false-positive-rate gap of 0.1191 while its AUROC moves by 0.0001.

## Limits and open problems they name
Clustering count, stage count, bin count, quantile levels and hidden-state count are all fixed heuristics whose sensitivity was never swept. Relative-depth staging assumes layers at similar fractional depth do similar work, which the authors flag as an assumption the arity correction only partly addresses, and the correction only approximates dependence between layer scores. They concede that the family monitor does not uniformly beat per-network baselines, especially on hard near-OOD data. Future work is larger, more controlled family collections and other modalities and tasks.

## What we take from it
A **measure** and two **warnings**. The measure: normalised difference of mean activation-derived scores between models over comparable relative-depth positions, with the ratio of cross-family to within-family as a single number saying how far the shared computation extends. The first warning: an aggregator over a variable number of terms (here a maximum over the layers in a stage, but the same applies to any sum-of-contributions statistic over units, heads or features) must be corrected for the arity, or the comparison across models with different counts is just order statistics. The second: a ranking metric and an operating-point metric can disagree by an order of magnitude on the same rows — a 0.0001 AUROC difference sat beside a 0.1191 false-positive gap — so any threshold we set from a calibrated quantile must be reported with its realised operating cost on the hard cases, not only with its ranking score. Also a **framing**: the paper treats "which parameters or which family" as an input to the monitor's design, and shows a single pooled fit costs essentially nothing in ranking performance — evidence, at least for small image models, that cross-model activation statistics transfer.

## Tags
unit: layer | feature
form: probe
method: probing | other
eval: benchmark | prediction/simulation
goal: safety/auditing | evaluation-of-methods
