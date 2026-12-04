「Perceptual transfer in vision-language models, read through a parameter merge and a bidirectional layer swap」

- **Key:** arxiv-2612.05958
- **Authors / organisation:** Jiashu Li, Tianyu Gao, Qinglong Liu, Jinping Wang, Zimin Xia, Maolin Wang, Ye Wei, Zhiqiang Gao; Wenzhou-Kean University (International Frontier Interdisciplinary Research Institute), Matrix Intellitech Quantum Technology (Shanghai), City University of Hong Kong, University of Chinese Academy of Sciences, Southern University of Science and Technology
- **Date:** 2026-12-03
- **Link:** https://arxiv.org/abs/2612.05958
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Their starting complaint is about how the field credits a perception fix: an approach is called an improvement when a benchmark score moves, and the score cannot say what inside the model changed, where the change lives, or which part of the network turns it into a better answer. They want a layer-by-layer account of perceptual knowledge in a vision-language model — where geometric information becomes readable from the visual stack, and where an injected change to the visual stack actually pays off downstream. Model merging is used because it gives them a knob they can turn without training the language model, so any change they see can be attributed to the perception side. The larger goal is targeted adaptation: if the answer turns out to be a band of layers, future work can aim there instead of re-tuning the whole tower.

## What they studied

Three instruction-tuned open checkpoints around 7-8B parameters with a vision encoder, a projector and a language model (LLaVA-Next with Llama-3 8B, InternVL3 8B, Qwen2.5-VL 7B). The unit of analysis is a **visual layer** plus the projector: a single index in the encoders, and the whole set of parameters of a layer treated as one block. Data are four geometry corpora (PGPS9K, Geometry3K, UniGeo, PGDP5K) for building edits and five visual-maths benchmarks (MathVista test-mini, MathVerse with its text-and-vision subsets, MMStar, DynaMath, MathVision) for scoring. A separate synthetic probe set of 5,500 rendered 256x256 diagrams with four attribute labels is used to measure readability, and is kept apart from both the edits and the scoring.

## How they did it

Two differences against the same base encoder, subtracted and then mixed. First they fine-tune only the perception modules (encoder plus projector; weights of the language model frozen) on a geometry corpus, using diagram-to-description targets, and take the difference from the base as a "perception vector"; the checkpoint's own instruction-tuned version contributes its own difference from the same base. Both vectors are then combined linearly, `base + lambda * (instructed difference) + (1 - lambda) * (geometry difference)`, with lambda fixed at 0.8 — a training-free merge of two stored changes, no gradients in the merge step. Four geometry sources produce four merged models per backbone. Scoring is ordinary benchmark accuracy, three runs each. Then two interventions on the merged model. (i) A **backward swap**: one visual layer at a time is replaced by the same layer from the base model, and accuracy is re-scored — a drop marks a layer whose transferred parameters were doing work. (ii) A **forward swap**: starting from the base model, one visual layer at a time is replaced by its merged counterpart, and accuracy is re-scored — a rise marks a layer where inserting the change is enough. Finally, layer-wise linear probes (mean-pooled features, frozen encoder, one classifier per layer per attribute, closed-set exact match) measure when each geometric attribute is readable. Controls include a supervision-weakened arm that keeps primitive and symbol annotations but removes relation predicates, three pooling schemes, a learning-rate sweep for the probes, a coefficient sweep over lambda, and three other merge rules (TIES, DARE-TIES, DARE with linear mixing).

## What counts as an explanation here

A **layer-attribution**: a profile over visual depth of (a) readability of an attribute from that layer's pooled features, and (b) the accuracy change caused by adding or removing the merged parameters at that layer. It is partial and local — correctness of the layer claim is established by agreement between the two swap directions and across backbones, not by showing which units or directions inside a layer carry the information. It does forecast in a weak sense: the authors use the profile to predict that a future adaptation aimed at middle layers will pay off more than one aimed at the ends. Nothing here predicts a per-example effect, and the probes are explicitly labelled as readability, not as evidence that the layer forms the capability.

## How they judged success

Benchmark accuracy per subset, averaged over three runs, for the merge's headline; the same accuracy re-measured once per layer for both swap directions (a full layer-by-accuracy curve); held-out probe accuracy on a 0.7/0.1/0.2 split with balanced classes and exact match (chance at one half for line presence, one third for the other three); per-few-shot comparisons of full versus relation-weakened supervision; a lambda sweep from 0.1 to 1.0; a cross-merge-rule comparison on the two most vision-dependent columns; and a destructive control (uniform 1/N masking of a layer's weights) as a reverse check on the layer profile. No statistical intervals or seed-level spreads are reported, and the "best layer" numbers come from a curve with no disclosed selection protocol for the peak.

## What they found

The merge moves scores but selectively, not uniformly. Under its strongest geometry source, LLaVA-8B on MathVista goes from 37.4 to 38.5 and its MathVerse vision-dominant subset from 21.1 to 25.4; InternVL-8B reaches 66.5 on MathVista from 65.6; Qwen2.5-VL 7B reaches 66.3 from 65.5 on MathVista, with its Vision-Only subset at 33.1 against 30.8. The best transfer source is not the same across backbones (UniGeo for InternVL, PGPS9K for Qwen), which the authors read as the transfer depending on what the base already represents. Probing gives a clean two-stage picture: primitive attributes (line presence, angle type) rise early and plateau or sag, while relation attributes (parallel/perpendicular/intersect, intersection count) peak in the middle of the encoder. The probe ablation also shows the two stages differ in difficulty: best-layer accuracy is about 94.0 percent for line presence and 93.33 for angle type, but 75.33 for line relation and 77.33 for intersection count — the top layer reads the primitives well and the relations poorly. Merging raises relation-level probe numbers more than primitive-level ones. Both swap directions agree that the middle layers (the authors point to layers 9-17) carry the most effect: removing merged parameters there hurts most, and inserting them there helps most; ends are quiet. Relation-weakened supervision keeps most of the gain (its MathVista score is 65.4 against 66.3 for full supervision, with subsets in between), so the improvement is not only "exposure to geometry text", but a large part of it is. Merging also beats using the fine-tuned perception modules directly on Qwen (66.3 against 60.7) while barely moving LLaVA (38.5 against 38.1). The merge rule matters for the ordering on the two hardest columns: TIES leads on Vision-Only (35.1 against 33.1 linear) and linear leads on MathVision (26.9 against 26.3 TIES, 21.3 for DARE-TIES).

## Limits and open problems they name

The probing claim is readability, not causality — the authors say this themselves and call the swap experiments the causal half. Only geometry; they name generalisation to other perceptual knowledge as future work. The edit needs a tuned perception module to exist (which their own text says could be skipped if one is available). The merge is a single coefficient chosen on one benchmark, and the cross-rule comparison is run at a single coefficient for all rules. They detect and remove training/eval overlap, but the training corpora are themselves geometry data, so the benchmark subsets most improved are the ones closest to the training domain.

## What we take from it

(1) **A design to copy, not a result:** the pair of swaps in opposite directions, scored on the same endpoint, is the cheapest argument available that a *block* of parameters carries an effect under intervention, and it costs two re-scorings per layer rather than a retrain. It is the block-level version of the folder's switch rule. (2) **A measure split to borrow:** a layer's contribution measured by removal and by insertion are two different quantities, and agreement between them is the evidence; neither alone is. In our terms, an ablation that hurts and an injection that helps are the two arms of one test. (3) **A blunt warning:** the probe curve and the effect profile are *different* objects here, and on the authors' own data the layer where an attribute is most readable is not the layer where the edit pays — primitives peak early while effect peaks mid-stack. A folder that reads a probe curve as a map of mechanism will be wrong in the same way. (4) **A candidate predictor we can test:** the destructive 1/N mask profile as a prior, and the readability-minus-effect gap as a quantity — predict the swap result from the mask profile and check rank agreement. Nothing in this paper tests that; it is the opening.

## Tags

unit: layer
form: description
method: weight-analysis
eval: ablation | patching | benchmark
goal: understanding
