# Debiased Cache Hierarchy: Revealing Class Structure and Source Activation in Visual Cache Models

- **Key:** arxiv-2612.01984
- **Authors / organisation:** Haijian Lai, Bowen Liu, Chan-Tong Lam, Benjamin K Ng (Macao Polytechnic University, Macao SAR, China); João Macedo, Cesar A. D. Teixeira (CISUC, DEI, University of Coimbra, Portugal); Sio Kei Im (Macao Polytechnic University)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.01984
- **Kind:** paper
- **Read from:** full text (v1 HTML: abstract, S1-S5, Table 1-7 read cell by cell, supplementary S1-S4 including Tables 1-6 of the supplement; References as structure only)
- **Relevance to us:** 2 (useful)

## What they wanted, and why

A retrieval cache — store labelled features, answer a query by retrieving similar ones and aggregating their labels — is normally judged only by its top-1 hit. The authors argue that a cache response is a full competition profile over classes, produced by feature geometry, and therefore carries relational information that the top-1 read throws away. Their larger aim is a diagnostic: given a frozen backbone and a labelled memory bank, print what the feature space says about how the stored classes relate. The paper is explicitly framed as an analysis tool rather than a better classifier, and it is the analysis that matters for us, because it is a case where the *same* object (a matrix of class responses) yields two different readouts, one profitable and one not, and the profitable one only works after a specific correction.

## What they studied

Frozen visual backbones: CLIP-ViT/L14 and DINOv2 (and their probability-space average). Labelled memory banks over CIFAR-100, ImageNet-1K, Food-101, CUB-200 and long-tailed iNaturalist21 at family level. The unit of analysis sits between weights and whole model: it is the per-query class-response matrix `P` (N queries × K classes) formed by kernel-weighted retrieval over memory features, aggregated to a K×K directed reassignment matrix, then a symmetrised affinity and an average-linkage dendrogram. No weight, head or attention circuit of any network is read; the object is a readout built from a frozen feature space.

## How they did it

Affinities between a normalised query and each stored feature are exponential in negative cosine distance, with a sharpness `γ` (Eq. 1); they are summed per class and row-normalised into cache probabilities (Eqs. 2-3). The cache-selected source class is the row argmax. That source is masked out and the remaining mass renormalised (Eq. 5), and these masked rows are averaged by source class into a directed matrix Q telling how much mass flows from source a to target b when a is removed from the competition (Eq. 6). Because global popularity of a target can masquerade as a source-specific relation, Q is debiased by subtracting each target's global cache prior and clipping negatives (Eq. 8, the "Added Value" measure), row-max normalised, symmetrised, and turned into a dissimilarity for average linkage (Eqs. 9, Algorithm 1). They sweep sharpness `γ`, compare against L2H applied to cache probabilities (raw and log), a "raw reassignment" variant with no debiasing, a log-lift variant, centroid linkage, confusion-matrix constructions, and the published logits-based hierarchy L2H-TURTLE. The main hierarchy reporting sharpness is fixed at γ=5 for every headline number and never chosen on superclass or WordNet labels; a flat-tuned γ is reported separately only to show that flat accuracy and hierarchy quality diverge. They also sweep memory size on iNaturalist21 (cap 300, cap 1000, full) and track the fraction of classes that are never selected as a source.

## What counts as an explanation here

Not a mechanism of the model and not a surrogate that predicts a forward pass. The explanation is a **structure induced from a readout**: a hierarchy of classes plus a directed relation matrix, plus two named diagnostic quantities (the empty-source-row rate and "target-side concentration"). It is partial by construction — the authors say the K×K aggregation discards per-sample resolution and "cannot reorder or sharpen any individual prediction" — and it is meant to describe the frozen feature space's class geometry, not the network's computation.

## How they judged success

NMI against CIFAR-100's official coarse superclass cut (K=20) with ARI, Hungarian ACC and Dendrogram Purity from Kobren et al.; a train-query bootstrap over resamples (B=1000); on ImageNet-1K, NMI against six WordNet/BREEDS references (artifact/organism, Entity-13, Entity-30, Living-17, Nonliving-26, bird subtree) scored on an induced-subtree cut containing only labelled leaves; on iNaturalist21, NMI at order/class/phylum cuts; a γ sweep; an ablation adding one component at a time; a linkage swap; a cross-backbone table; and a per-class reliability diagnostic scored by cross-validated R² gain and label-free sign accuracy with a class-label permutation test.

## What they found

Clustering the raw cache matrix recovers almost nothing (NMI 0.294 on CIFAR-100 coarse), while masking the selected source jumps to 0.748, and subtractive debiasing takes it to 0.805 (ARI 0.631, DP 0.727), above Confusion-Centroid at 0.771 and the logits reference L2H-TURTLE at 0.774; the DCH bootstrap interval is [0.788, 0.811]. On ImageNet the artifact/organism split reaches NMI 0.930 against 0.697 for L2H-TURTLE and 0.104 for Confusion-Sim, and DCH leads five of six references; the loss on Living-17 (0.916 against Confusion-Sim's 0.945) is attributed by the authors' own decomposition to row-max normalisation, and the bird-subtree loss to debiasing. On long-tailed full memory at the default sharpness 91.0 percent of families are never selected as a source and taxonomy NMI collapses to 0.000-0.007; at γ=50 the empty rate drops to 0.453 percent and order/class/phylum recover to 0.771/0.710/0.783. The per-class reliability diagnostic predicts which classes a cache beats zero-shot CLIP on with sign accuracy 0.63 on CUB-200 and 0.70 on Food-101, but not on ImageNet.

## Limits and open problems they name

Sharpness must be chosen without hierarchy-label leakage (they fix γ=5 for reporting and report a full sweep rather than a winner); target-side concentration is a competition diagnostic and does not measure hierarchy quality by itself; one backbone family and four datasets; the long-tailed study is at one taxonomic level (kingdom is dropped as brittle); the per-class matrix cannot refine individual predictions; ImageNet references label only subsets of the 1000 classes; and characterising source activation across more backbones and datasets is named as future work. The supplement also states plainly that keyed-in leaf adjacencies (e.g. bolo tie next to bald eagle) reflect what the backbone treats as nearest neighbours rather than leaf labels, so the tree can be right for the wrong reason.

## What we take from it

A **method** and a **measure**: (1) when a component's importance is read from a competition profile, the correction for global popularity is what separates a real source-to-target relation from a shared prior, and both corrected and uncorrected versions must be printed; (2) a readout's *availability* is a separate axis from its *quality* — the same K×K matrix is silent or rich depending on a knob, and the paper prints the availability rate (empty source rows) beside the score so a collapse is not mistaken for a mechanism; (3) the row-normalisation trade — comparable across sources versus faithful in magnitude — is chosen deliberately and its cost is reported per reference rather than averaged away; and (4) a readout that is a diagnostic must not be sold as a predictor, which the paper enforces by reporting that the same matrix fails to predict reliability on ImageNet. Transfers as a discipline for any feature-relation, importance or attribution matrix we publish.

## Tags

unit: feature | direction
form: graph | probe
method: probing | weight-analysis | other
eval: benchmark | prediction/simulation | human-rating
goal: understanding | science | evaluation-of-methods
