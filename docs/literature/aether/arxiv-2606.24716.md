# Evaluating the Interpretability of Sparse Autoencoders with Concept Annotations

- **Key:** arxiv-2606.24716
- **Authors / organisation:** Jonas Klotz (BIFOLD, TU Berlin), Cassio F. Dantas (INRAE, UMR TETIS / Univ Montpellier), Pallavi Jain and Diego Marcos (Inria, EVERGREEN / UMR TETIS), Begüm Demir (BIFOLD, TU Berlin)
- **Date:** 2026-06-23
- **Link:** https://arxiv.org/abs/2606.24716
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Sparse autoencoders for vision models are being evaluated mostly by reconstruction numbers, sparsity, and a handful of hand-picked activating images. None of those says whether a latent corresponds to a concept a person would name. The authors take the hard line that alignment between latents and human-meaningful concepts cannot be assumed from architecture or from how well the SAE reconstructs, and must be measured against annotated concepts directly. Their aim is an evaluation a practitioner can run without a user study: annotate concepts, match latents to them, then check by intervention that the match is causal rather than correlational. The larger stake is the same one this survey keeps running into - that a dictionary reading is only as good as the test it has been put to.

## What they studied

Frozen final-layer image embeddings from CLIP ViT-L/14 and DINOv2 ViT-S/14, on CUB-200-2011 (fine-grained bird attributes) and MS-COCO (object presence). Four SAE families - TopK, BatchTopK, Matryoshka and JumpReLU - at dictionary sizes 128, 256, 512, 1024, 2048 and 4096, with K=32 active units for the TopK-based variants, 50 epochs each. Analysis unit: one latent, binarised to fired or not, and then a **coalition** of latents per concept. Evaluation unit: one annotated attribute or object category, matched to a latent set, and then re-tested on synthetic image pairs that differ in exactly that one attribute. Two synthetic benchmarks are built for the intervention arm, synCUB (attribute edits on single birds) and synCOCO (object removal in multi-object scenes). Controls: an untrained TopK SAE, a randomly activated dictionary, and a supervised per-attribute logistic probe on the raw embeddings as an upper bound.

## How they did it

1. **Binarise everything.** Ground-truth annotations are binary attribute vectors; latents are thresholded at positive activation. The binarisation is deliberate - magnitude-encoded multiplicity is treated as a failure of disentanglement rather than credited.
2. **One-to-one matching as the baseline.** For each attribute, take the single latent with the best F1 against the annotation column.
3. **Many-to-one matching as the proposal.** FBMP, a fully binary matching pursuit: at each step greedily add the latent that best complements the running approximation under an F-beta criterion (beta at or below one, to favour precision since several latents will be combined), update the residual by AND with the complement of the new latent, update the approximation by OR, and stop when F1 no longer improves. The residual update is what stops the coalition filling up with redundant copies of the same latent.
4. **Score the matching.** MATCHScore is F1 between the attribute's annotation and the AND of its selected latents, averaged over attributes. Because bigger dictionaries give spurious matches more chances, the reported number is delta MATCHScore: MATCHScore minus the same procedure run on an untrained SAE.
5. **Build single-attribute interventions.** synCUB: Flux2 edits a base bird toward a reference image's target attribute, holding identity, pose and background; restricted to a 33-class subset and 45 attribute concepts. synCOCO: Flux2 removes one object category chosen by lowest instance count (ties to largest area), holding the rest of the scene. Both are checked by a trained multi-label ResNet-50 filter and then reviewed by the authors.
6. **Validate causality.** TAPAScore: for each image pair, take the matched latent sets for the attribute added and the attribute removed; the concept's state is the maximum over its latents, so the signed response is the change in that maximum. Average the add-response and the remove-response over pairs and subtract. A selective encoding gives a large positive number; a latent that fires on context rather than on the concept does not.
7. **Run the sanity checks.** Compare trained, untrained and random activations under five metrics - CKNNA, FMS, MS, MATCHScore and TAPAScore - to see which of them can tell a learned dictionary from a random one.
8. **Sweep the capacity knobs.** Dictionary size from 128 to 4096 for all four families on both datasets and both backbones, coalition size k, sparsity K from 8 to 128 at a fixed dictionary size of 1024, and a leakage control that measures drift on attributes that were never touched.

## What counts as an explanation here

A **matched set of latents per named concept, plus a signed causal test of that set**. The explanation of "yellow throat" is "these up to three latents, whose OR covers the annotation, and which move in the right direction when a yellow throat is painted on and when it is removed". It is deliberately not a word per feature and not a global reading: the paper's own stance is that a latent matching an annotation statistically is a hypothesis, and only the perturbation response promotes it. Coverage is partial and explicitly bounded by the annotation vocabulary - the authors say concepts absent from the annotation set cannot be matched at all, and speculate that the unmatched latents cover low-level or background structure.

## How they judged success

Delta MATCHScore (F1 against annotations, minus an untrained-SAE baseline of the same procedure, averaged over attributes, with a supervised linear probe drawn as the ceiling); TAPAScore (mean add-response minus mean remove-response on the synthetic pairs, with add set to zero for removal-only synCOCO); a three-way sanity check of trained vs untrained vs random activations; Pearson correlation between matching score and TAPAScore across configurations; and a leakage control that reports mean absolute drift on untouched attributes. Synthetic-data quality is itself controlled: a ResNet-50 attribute classifier filters generated pairs, every retained pair is reviewed by a human, and a blind re-curation of 150 flagged against 150 unflagged pairs per dataset tests whether the automatic flag carries signal (synCUB rejection 20.7 percent against 10.7 percent, Fisher p = 0.025; synCOCO 41.3 against 32.7, p = 0.15).

## What they found

- **Most standard SAE metrics fail the sanity check.** Averaged over all dictionary sizes on CUB and COCO with CLIP, the monosemanticity score (MS) barely moves between trained, untrained and random dictionaries; FMS separates on CUB but not on COCO; and CKNNA goes *up* for the untrained SAE relative to the trained one, i.e. the neighbourhood-preservation metric rewards a frozen random encoder. Only MATCHScore under either matching and TAPAScore clearly drop under both untrained and random conditions, with TAPAScore nearest zero.
- **Coalitions beat single latents, at every vocabulary size.** FBMP outmatches one-to-one matching across all four SAE families, both datasets and both backbones, with FBMP at beta 0.5 giving the best scores; a check with k up to 20 on CUB shows half of the attributes resolved with five latents or fewer, and coalition sizes above ten are read by the authors as evidence the concept was not learned. Recognising decomposition explicitly is also the mechanism: "yellow head", "yellow crown" and "yellow throat" may share one yellow latent, which a strict one-to-one assignment cannot express.
- **Capacity does not buy interpretability.** On CUB the delta MATCHScore is non-monotonic: BatchTopK and Matryoshka peak at 512 and 256 and then fall; TopK climbs to 2048 and drops at 4096; JumpReLU dips at 256 and climbs. On COCO the matching curves keep rising or flatten late, but TAPAScore stops following them: on synCOCO, alignment climbs to about 512-1024 and then declines for BatchTopK, TopK and JumpReLU, so the largest dictionaries score better on statistical matching and worse on causality. The sharpest case is TopK on synCUB, where matching keeps rising with dictionary size while TAPAScore peaks early and then degrades.
- **The two metrics usually agree, and where they part is the finding.** Correlation between matching and TAPAScore is consistently positive on synCUB with FBMP, and weak or negative on synCOCO at large dictionary sizes - near zero for FBMP variants and negative for one-to-one F1. The authors' recommendation follows: moderate dictionaries, FBMP at beta 0.5 with k = 3, scored together with TAPAScore.
- **Sparsity behaves the same way.** At a fixed dictionary of 1024, matching peaks at K of 16 to 32 and falls for larger K on CUB, and TAPAScore on synCOCO peaks at K = 32 - the paper's default - so both knobs point at the same moderate setting.
- **The drift control holds.** Mean absolute drift on untouched attributes is 0.21 +/- 0.04 on synCUB and 0.12 +/- 0.01 on synCOCO across variants, which the authors take as evidence that the TAPAScore numbers are not an artefact of latents drifting unselectively.
- **Magnitude-aware matching does not win.** Replacing the binary criterion with non-negative orthogonal matching pursuit on raw activations is competitive on COCO at small to moderate sizes but falls below the untrained baseline on CUB, and sits below FBMP on both causal arm sets.
- **Effect sizes are left to the figures.** The main matching and TAPAScore curves are plotted per dictionary size without printed tables, so this entry quotes the shapes and the few numbers given in the text and appendix, and no value is read off a plotted point.

## Limits and open problems they name

- **Annotations are the ceiling.** Matching quality is bounded by the completeness, granularity and noise of the human annotation set, and because TAPAScore builds on matched sets, that bound propagates into the causal test. The paper's own qualitative figures show the failure modes: a colour latent that does not respect upperparts versus underparts, a "sports ball" latent that fires on tennis context, a rare attribute with no dedicated latent at all because the data barely contains it.
- **Unmatched latents are unexplained.** The authors hypothesise that latents matching no annotated concept may carry low-level or background structure, and leave that open.
- **Vision encoders only, one token per image.** Everything here is a single pooled embedding from a frozen backbone, so the framework has not been tried on sequence positions.
- **Synthetic edits carry the causal arm.** Every TAPAScore number rests on Flux2 edits, filtered and hand-reviewed, but the labels are the authors' own; synCOCO keeps 2,534 of 9,000 generated pairs, and the residual error rate on synCUB is bounded only at roughly ten percent by the unflagged rejection rate.
- **The steering direction is named, not taken.** Turning TAPAScore from a measurement into an intervention on downstream predictions is listed as future work.
- **No cross-model claim.** Two backbones and two datasets, all small or mid-sized; nothing here says whether the moderate-capacity preference holds at the scale of a large language model.

## What we take from it

- **Method (the reusable one):** decompose a concept's attribution into a *coalition* chosen by greedy complementary selection rather than a single argmax unit, and score the coalition by F-beta with beta below one. This is the concrete, cheap version of "the unit is a group" that the manifold paper argued for, and it needs only binarised activations.
- **Measure (and a baseline we must run):** a matching score over a larger dictionary is inflated by chance matches alone, so the honest number is the difference from the *untrained* dictionary of the same shape. The untrained arm is not optional - it is the arm that converts a match into a claim.
- **Method (the validation pattern worth copying):** a statistically aligned unit set is promoted to an encoding only by a paired intervention with the concept changed and everything else held - signed add-response minus remove-response - plus a leakage control on attributes that were not touched. This is a two-sided prediction test that a probe alone cannot pass.
- **Warning (directly relevant to our metrics):** neighbourhood-preservation and monosemanticity proxies can rank a random dictionary above a trained one. A representation metric we ship has to be reported with its behaviour on untrained and randomised baselines, or it is not a metric.
- **Warning (the one that repeats across this folder):** more capacity reliably improves the statistical score and can simultaneously worsen the causal one, so "bigger dictionary is better" is a statement about the proxy. A readout's quality claim has to name which of the two it is.
- **Shortcut:** an intervention dataset built by editing a single factor with an image model, then filtered by a classifier and hand-curated, is a practical way to get counterfactuals in domains where they do not naturally occur - and the classifier-plus-human review, with a blind re-curation of flagged pairs, is the quality protocol to reuse.

## Tags

unit: feature
form: dictionary
method: SAE
eval: faithfulness
goal: evaluation-of-methods
