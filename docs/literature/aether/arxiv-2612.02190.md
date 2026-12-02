# HyperTree: Scalable Unsupervised Hierarchy Discovery in Hyperbolic Space

- **Key:** arxiv-2612.02190
- **Authors / organisation:** Thomas Lang, Kevin Sidak, Anna Beer, Sebastian Tschiatschek, Yllka Velaj, Claudia Plant (Faculty of Computer Science, University of Vienna; other affiliations per the build's affiliation block)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02190
- **Kind:** paper
- **Read from:** full text (arXiv v1 HTML, the only build, NeurIPS 2026 accepted; abstract, S1 Introduction, S2 Hyperbolic Geometry, S3 Related Work, S4 with S4.1 on the joint loss and Proposition 4.1, S4.2 on the rectified hyperbolic LCA with Definition 4.2 and Propositions 4.3-4.4, S4.3 on rejection sampling and Theorem 4.5, S5.1-S5.5 with Tables 2 and 3 read cell by cell, S6 Conclusion and Limitations; Appendices A.1-A.2 (notation table and manifold operations), A.3.1-A.3.5, A.4.1-A.4.3 (proof bodies, read for their statements), A.5.1 datasets and A.5.2 metric definitions, A.6.1-A.6.6 implementation and hyperparameters, A.7.1-A.7.6 ablation sections with Tables 11-16 read cell by cell; the NeurIPS paper checklist read in full as boilerplate; Figures 1-4 read through captions and restating prose, no value taken from a plotted point; the References block as structure only)
- **Relevance to us:** 2 (useful)

## What they wanted, and why
Image datasets carry a taxonomy — ImageNet's classes sit inside WordNet, iNaturalist's species inside a
biological tree — and the authors want a representation that recovers that tree from images alone, with no
class labels and no access to the taxonomy being scored against. Hyperbolic geometry is the natural
setting because its volume grows exponentially, so a tree embeds with low distortion in very few
dimensions where Euclidean space provably cannot. Two things have blocked this: prior methods either need
class supervision, or they stop working past a few thousand points because the standard hierarchy cost is
cubic in the number of points. The paper is aimed at closing both gaps in one framework, so the larger
goal is a label-free embedding whose *depth structure* — not just its neighbourhoods — matches a
reference taxonomy at ImageNet scale.

## What they studied
A hybrid network: a Euclidean backbone (ResNet-50 pretrained with SimCLR, or a frozen DINO-pretrained
ResNet-50, or the frozen ViT-B/16 image encoder of BioCLIP), a Euclidean projection head that narrows to
16-256 dimensions, a feature-scaling layer, an exponential map into a hyperbolic manifold, and one
hyperbolic linear layer producing a 16-, 32- or 128-dimensional embedding in either the Poincaré Ball or
the Hyperboloid at curvature magnitude 1. Four image benchmarks: CIFAR-100 (100 classes, WordNet chain
extended to eight levels), TinyImageNet (200 classes, seven levels), ImageNet-1k (1,000 classes, eight
levels, evaluated on a stratified 10,000-image validation subsample) and iNaturalist-2018 (8,142 species,
the supplied seven-level biological taxonomy, full validation split). The unit of analysis is the
*embedding of a point* and the *tree decoded from the embeddings*; no weights, heads or features are
inspected.

## How they did it
Training optimises a weighted sum of an InfoNCE contrastive loss on negative geodesic distance and a new
hierarchical loss. The hierarchical loss replaces Dasgupta's cubic cost with a normalised triplet quantity:
each triplet gets a cost built from its three pairwise similarities minus a temperature-softmax weighting
of how deep the three pairwise lowest common ancestors sit, the triplet is normalised by its own attainable
range, and the loss is the average of these normalised triplets. Because that average is a ratio of
expectations under uniform triplet sampling, it is estimated by importance sampling with a rejection
scheme — draw triplets from the batch, accept with a probability proportional to the triplet's reachable
range — and Theorem 4.5 gives the number of accepted triplets needed for a guaranteed error, which depends
only on the target precision and confidence, not on dataset size (they use roughly 27,000 per step for a
target deviation of 0.01 at a failure probability of 0.01). The training recipe is staged: contrastive
pretraining for the from-scratch backbones, then joint training where the hierarchy weight is ramped from
1 to 5 over the first 250 epochs and the softmax temperature annealed from 0.2 to 0.1. Evaluation decodes a
dendrogram three ways — Ward or other linkages on pairwise geodesic distances, and an "LCA-induced tree"
built by single linkage directly on rectified-LCA depths — and scores it against the known taxonomy.
Baselines are SCAN and SeCu (Euclidean deep clustering) and HIER (a *supervised* hyperbolic method), all
fed through the same evaluation code; the paper also reports its own model at epoch zero of joint training
as a matched anchor, so the training gain Δ is separated from encoder quality and head architecture.

## What counts as an explanation here
A recovered tree plus a geometric coordinate: the depth of a point's lowest common ancestor with another
point is proposed as the meaning of "how general is what these two share", and the LCA depth is the
quantity the loss targets and the decoder reads. The explanation is a *structure* (a hierarchy) compared
against a known structure, not a description of a mechanism, not a dictionary of units, not a causal claim
about which neurons produce the structure. It is explicitly partial: the paper says a representation can
learn to preserve relationships at several levels of granularity without seeing the taxonomy, and leaves
open where the two decoders disagree and why.

## How they judged success
Hierarchical dendrogram purity (hDP): for each pair of evaluation points sharing an ancestor at a level of
the ground-truth hierarchy, score the purity of the learned tree's subtree at their lowest common ancestor
with respect to that ancestor's class set, then take the pair-count-weighted average. Secondary metrics:
fine-class 1-NN accuracy under geodesic distance and flat-clustering NMI after cutting a Ward dendrogram
into as many clusters as there are fine classes. Controls and ablations: a seed-matched epoch-zero anchor
for every Δ; a decoder ablation over single, average, complete and Ward linkage on the same embeddings; a
loss-component ablation (contrastive-only and hierarchical-only at otherwise identical recipes); a latent
dimension sweep at 16, 32 and 128 against HIER and SeCu; a depth-by-depth hDP breakdown against a
random-label-permutation floor averaged over five permutations; and a curvature ablation at 0.1, 0.3 and
1.0. Three seeds where cheap, one seed for the heavy ablations, with seed 1 shared across anchor,
ablation and multi-seed rows so the comparisons are matched.

## What they found
Under the shared Ward decoder HyperTree beats SCAN, SeCu and the supervised HIER on all three datasets
where baselines exist: CIFAR-100 hDP 0.898 (Poincaré Ball at 16 dimensions) against HIER's 0.797, TinyImageNet
0.862 against 0.447, ImageNet-1k 0.934 at 32 dimensions against 0.531. On iNaturalist-2018 there are no
baselines and the Poincaré Ball reaches 0.921. Training gains over the epoch-zero anchor on the LCA-induced
tree are positive on all four datasets: +0.173 on CIFAR-100, +0.046 on TinyImageNet, +0.097 on ImageNet-1k
and +0.111 on iNaturalist-2018 for the Poincaré Ball, and the ablation reproduces the shape — at CIFAR-100
the anchor reads 0.735, contrastive-only 0.846, hierarchical-only 0.733 and joint 0.912, so the hierarchy
term alone is worth almost nothing and the joint objective carries the result. Decoder choice barely moves
three of four datasets (CIFAR-100 Poincaré Ball sits between 0.898 and 0.911 across four linkages and the
LCA tree) but moves iNaturalist-2018 by about 0.04, where average and Ward linkage beat the LCA-induced
tree. The Poincaré Ball beats the Hyperboloid under both decoders on all four datasets, though sometimes by
less than seed spread. Fine-grained recovery is where the method is weakest: at ImageNet-1k HyperTree's
1-NN accuracy is 0.235 against SeCu's 0.604, and flat NMI is 0.736 against 0.777 — the hierarchy is
recovered while the fine class is not, which is the finding the depth breakdown makes explicit:
floor-adjusted margins are largest at intermediate depths (+0.446 at depth 3) and shrink toward the finest
levels (+0.225 and +0.264 at depths 6 and 7), where supervised HIER has the larger margin (+0.424 and
+0.461). Larger latent dimensions do not help under the low-dimension recipe (CIFAR-100 0.898 at 16
against 0.785 at 32 and 0.758 at 128), and on iNaturalist-2018 the best curvature depends on the decoder
(c = 1.0 best on the LCA tree, c = 0.3 best under Ward).

## Limits and open problems they name
The largest experiments (ImageNet-1k, iNaturalist-2018) use frozen backbones, so whether end-to-end
training would improve hierarchy recovery at that scale is untested. The two decoders prefer different
curvatures on iNaturalist-2018 and the paper only notes that tracing where they disagree might reveal
which branches are decoder-sensitive. Non-default dimensionalities were run at a single seed and without
re-tuning, so gains at higher dimension are not ruled out. Their stated reason for not using Yan et al. as
a numerical baseline is that the official implementation was missing loss components and errored with
standard backbones. What the paper does not say, and the numbers do say: Ward linkage is used as the
*common* decoder for cross-method comparison even though the authors concede it loses its
variance-minimising interpretation on geodesic distances — it is chosen for comparability, not because it
is right for the manifold; and the hierarchies being predicted come from WordNet chains the backbone was
never trained on but which the ImageNet classifier world has seen extensively, so "unsupervised" here means
no labels in the loss, not no taxonomy in the pretraining distribution.

## What we take from it
A method, a measure, and two warnings.

The measure is the cleanest *known-set-against-recovered-set* instrument this folder has found: score a
recovered structure against a known structure with a pair-weighted subtree purity, and always carry a
seed-matched anchor so the training gain is separated from the encoder's gift. The anchor is the part we
should copy: the ablation shows contrastive-only already reaches 0.846 against a 0.735 anchor at
CIFAR-100, and the hierarchy term alone reaches 0.733 — i.e. nearly all of the anchor's gap is closed by
the *other* loss, and the joint objective is what actually adds. Any probe or feature set we report as
"recovered" should be scored against a known set with the same discipline, and against its own
pre-training anchor.

The first warning is about decoding: a score is a joint property of representation and decoder, and the
paper shows its own score moving by 0.04 on the one dataset with the largest leaf count purely from
switching linkages. So when we report a recovered structure, the decoder is part of the claim, and a
decoder that flatters us on one dataset must be shown not to flatter us on the next.

The second warning is sharper, and it is the one worth carrying: **a hierarchy can be recovered while the
fine-grained discrimination that the hierarchy's leaves stand for is lost.** At ImageNet-1k the tree score
is 0.934 and the 1-NN accuracy is 0.235 against a Euclidean clustering baseline's 0.604, and the depth
breakdown locates the loss exactly at the finest levels. High-level structure is cheap in hyperbolic space
because exponential volume gives it for free; it says nothing about whether the representation can tell
its leaves apart. For us: **any claim that a representation "captures structure" ships a fine-grained
discrimination score beside the structural score, and if the two disagree the structural one is the one
that came from the geometry, not from the data.**

A framing worth borrowing: the LCA depth as a coordinate for "how general is what these two share" is a
hierarchical analogue of our depth-in-network story — both are claims that a scalar geometric position
carries a semantic axis — and the paper's honest recording of where that coordinate stops working (at the
leaves) is the shape of result we should pre-commit to producing.

## Tags
unit: whole-model
form: graph
method: training-interpretable
eval: benchmark
goal: understanding
