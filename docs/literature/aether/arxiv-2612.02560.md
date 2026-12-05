# Polysemanticity Persists Across Layers: Multi-Concept Feature Descriptions for Vision Models

- **Key:** arxiv-2612.02560
- **Authors / organisation:** Koray Tekin, Oliver Eberle, Laura Kopf (Technische Universität Berlin; Berlin Institute for the Foundations of Learning and Data)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.02560
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why
Automated neuron description has settled into a convention: one label per unit, produced by a labeler, a captioning model, or a search over a fixed concept vocabulary.
The authors start from the observation that this convention silently assumes the unit is monosemantic, and that the field's own evidence (the classic cat-face-and-car-front unit, polysemantic CLIP neurons, the way sparse autoencoders were introduced) says otherwise.
Their complaint is concrete and shows up as an error mode: given a unit that fires on a wading bird, stalactites and garments, every single-label method commits to one facet or retreats to a vague category word, and an audit or an edit based on that label removes the other facets along with it.
So they want a description procedure whose output can contain several things at once, each one attached to the part of the unit's behaviour it accounts for, and a number that says how many things that is.
The larger aim is to give the "is this unit one concept or several" question a measurement instead of an anecdote.

## What they studied
Individual units of vision models, treated as channels: post-ReLU channels of ResNet18 and of a Places365 ResNet50, and post-GELU hidden units of the MLP blocks of ViT-B/16.
Ten layers are evaluated in total — the four ResNet18 stages, four ViT-B/16 blocks, the Places365 ResNet50 classifier-feeding layer, and the ViT residual-stream class token (used only in the head-to-head benchmark, where the baselines fix that layer).
Fifty neurons per layer, drawn at random without filtering, the same neurons for every method.
Probing data is the full ImageNet-21k Winter 2021 release for all subject models, and the control activations come from each model's own validation split.

## How they did it
Five steps per neuron.
First, exemplars are collected by quantile rather than by peak: one image per level of a hundred-level grid spanning the top tenth of a per cent of the unit's activation distribution, so the sampled set covers strong-but-not-maximal firing instead of the single dominant trigger; the quantiles are estimated in one streaming pass over thirteen million images with a histogram quantile estimator.
Second, the exemplars are embedded with a self-supervised image encoder (DINOv2, a 1024-dimensional class token), centred against the mean embedding of a random reference sample, and partitioned by k-means into a fixed number of clusters.
Third, a vision-language model labels each cluster from the images nearest its centroid, with a prompt written for reproducibility by a text-to-image model — one prototypical subject in the singular, with visible colours, materials, textures and framing spelled out.
Fourth, every description is scored by synthesis: a text-to-image model renders thirty images from the description, those images are pushed through the subject model, and the unit's response to them is compared with its response to natural validation images by an area-under-ROC score and by a standardised mean-activation difference, reusing a published generation-based evaluation protocol.
Fifth, the set of descriptions is turned into two numbers: a polysemanticity score, which is one minus the mean pairwise cosine similarity of the description embeddings, and a concept count, obtained by merging near-duplicate descriptions with average linkage above a similarity threshold and then discarding descriptions whose synthesised images fail to beat the control.
A random-label control reassigns each neuron's five descriptions to a different neuron — under a derangement, so no set is reused — to measure how much of the best-of-five score is just the act of selecting a maximum.
A covariate analysis then asks whether a polysemantic neuron's separate concepts are served by separate units one layer upstream.

## What counts as an explanation here
A scored dictionary of natural-language concepts per unit, plus a count.
The explanation is partial by design: it claims to name the several things a unit responds to, with a per-description activation score that lets a reader see which facet the unit cares about most, and a per-unit number for how many distinct facets survive verification.
Nothing is claimed about mechanism inside the layer — no directions, no causal decomposition, no circuit.
The operational claim is causal in one narrow respect: a description is "supported" only if images generated from it drive the unit more than natural images do, so the account is tied to an intervention on the input rather than to a correlation with the unit's top activations.
Its predictive reach is small and explicit: it predicts that one label will cover a minority of a unit's verified concepts, and it predicts which upstream units co-activate with which facet.

## How they judged success
Primary metric: area under the ROC curve between activations on description-synthesised images (thirty per description) and activations on the model's own validation split, per neuron; reported as the mean over fifty neurons with a 95 per cent percentile bootstrap interval over neurons, and as the best description per neuron and the mean over all five.
Secondary: the share of neurons with a positive mean-activation difference.
Baselines are five published single-label methods, with published descriptions where they exist and authors' code re-run where they do not, all re-rendered and re-scored in one identical pipeline so that scoring is not a confound.
Controls are unusually thorough: the random-label selection floor, a held-out-image check (choose the best description on half its synthesised images, score on the other half), a one-choice-at-a-time ablation of pooling, sampling rule, clustering encoder and prompt style with Holm-corrected paired Wilcoxon tests, a sweep over the merge linkage and threshold, and a separate protocol rerun to check encoder-version sensitivity.
The concept-count claim is checked against the concern that a fixed cluster number would manufacture the count: monosemantic cases are shown to merge down to one, and the count is also reported after removing unsupported descriptions.

## What they found
The best description per neuron beats every baseline on all four benchmark layers (roughly 0.98, 0.99, 1.00 and 0.96 area-under-ROC on the shallow ResNet layer, the deep ResNet layer, the Places model and the transformer class token), with a positive activation difference for every neuron and a score of at least 0.9 for all but nine of the two hundred neurons.
The margin is smallest where the baselines are strongest — near the classifier, where methods that draw labels from the training classes come within a few hundredths — and largest at the shallow layer, where it widens to about a seventh of the whole scale.
The random-label control is the honest part of the comparison: simply taking the best of five unrelated descriptions reaches roughly three-quarters on the same metric, so the authors report their margin over that selection floor rather than over chance, and they also report the mean over all five descriptions, which involves no selection and still sits within a few hundredths of the strongest baseline on the convolutional nets.
Polysemanticity does not fade with depth: across the ten layers the mean number of verified concepts per neuron stays between about three and about four and a half, close to four overall, and nearly all neurons keep at least two concepts while about seven in ten keep at least four.
Shallow-layer descriptions are weaker and less often supported; the transformer's early blocks are worst because many of their units fire so rarely that most quantile levels land on images where the unit is silent.
The ablations are informative: exact top-100 sampling scores slightly better but finds noticeably fewer concepts, because it concentrates on the dominant trigger; a short prompt drops both score and concept count; the language-aligned clustering encoder reports more concepts, but the authors decline that gain on the grounds that its image space is the same space in which polysemanticity is measured, so the measurement shares the clustering's geometry.
In the cross-layer analysis, facets that look alike in embedding space share far more of their highest-ranked upstream units than chance would give, visually distinct facets share few, and sampling for joint activation with one facet-specific upstream unit isolates that facet's images.

## Limits and open problems they name
Units that respond to image *quality* rather than content — blur, watermarks, overlaid lettering — are both hard to describe and hard to score, and the generation-based score is structurally biased against them because synthesised images do not reproduce the defect; the authors identify this as a class of spurious-cue detectors they cannot yet name.
Hyperparameters are fixed rather than searched — cluster count, images per label prompt, the quantile window, the merge threshold — so concept counts are capped by the cluster count and depend on the merge threshold; the design-choice sweep covers one layer only.
Sparse units in the transformer's early MLP blocks are under-served by a global quantile window, which the authors propose to adapt per neuron's firing rate.
Cost is reported frankly: a full layer's quantile pass over the probing corpus and tens of hours of image synthesis per layer, dominated by the two generation stages.

## What we take from it
**(a) The selection floor belongs in every best-of-k number.** This is the single most transferable measurement in the entry: a learned pipeline that emits k candidates and keeps the best is partly scoring its own selection, and the correct baseline is k candidates from a mismatched neuron, not chance. For us: any readout that reports "best of k probes/descriptions/candidates" is reported alongside its derangement floor, and any claim of the form "the mean over k" is reported too, since that number carries no selection.
**(b) Sample by quantile, not by peak.** Their comparison of top-100 sampling with percentile-grid sampling is a clean demonstration that the exemplar-selection rule decides what you can see: the peak-heavy rule finds the dominant concept better and misses the rest, the quantile rule trades a little score for coverage. For us: any probe or diagnostic built from "the most activating examples" inherits the same blind spot and should be re-run with a quantile span before concluding that a unit is monosemantic.
**(c) Support by synthesis is a falsification test, not a description test.** A description counts only if images generated from it drive the unit more than a natural baseline; this turns a free-text label into a hypothesis with an outcome determined outside the labeler. For us: wherever a pipeline uses a language model to name an internal object, the name should be checked by generating the referent and measuring the unit's response, and names that fail are dropped rather than kept as prose.
**(d) Polysemanticity is the default state, not a deviation.** The folder has treated superposition as a phenomenon; this entry measures its per-unit footprint in ordinary vision models and finds several concepts everywhere, including in a transformer MLP where the basis is privileged. For us: any readout that assumes one meaning per unit starts from a false premise, and any model that predicts a single label per unit has a measurable error term.
**(e) Borrow the control, not the pipeline.** The pipeline is expensive and depends on two large generative models; the reusable parts are the derangement floor, the held-out-image selection check, the quantile sampling, and the one-choice-at-a-time ablation design.

## Tags
unit: neuron
form: description | dictionary
method: probing | other
eval: ablation | prediction/simulation | benchmark | human-rating
goal: understanding | evaluation-of-methods
