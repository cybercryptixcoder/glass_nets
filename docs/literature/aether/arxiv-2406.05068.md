# Classification Metrics for Image Explanations: Towards Building Reliable XAI-Evaluations

- **Key:** arxiv-2406.05068
- **Authors / organisation:** Benjamin Fresz, Lena Lörcher, Marco F. Huber; Fraunhofer IPA and the Institute of Industrial Manufacturing and Management (IFF), University of Stuttgart; FAccT 2024
- **Date:** 2024-06-07
- **Link:** https://arxiv.org/abs/2406.05068
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

A saliency map cannot be checked against a true importance field, because images have none, so the field grades maps with proxy scores that are themselves built on intuition. The authors point out that this stack of proxies can be arbitrary — a probe grading a probe — and that no one has shown the scores behave the way a measurement should behave on repeated use. They take a score that already exists (the Focus score, which asks whether a map puts its positive mass on the part of an image that actually belongs to the predicted class) and ask two questions: can more scores be read off the same construction, and can the resulting scores be tested for reliability the way a psychometrician tests a test. This is a step toward knowing, before a map is used in a clinical or safety-engineering decision, whether the number recommending it is even stable.

## What they studied

Unit: the *pixel-level attribution map* for one image and one target class, read through a *mosaic* — a 2×2 grid of four 224×224 images resized from real dataset images, two of them the target class and two of other classes, so the grid is 448×448 and each quadrant carries a known label. Two ImageNet-pretrained backbones, VGG11 and ResNet50, plus a B-cos-trained variant of each. Eight attribution methods: LIME, LRP, Integrated Gradients, Grad-CAM, Grad-CAM++, SmoothGrad, KernelSHAP, and B-cos (a model whose architecture makes the map intrinsic). Datasets: two two-class corner cases of 100 mosaics per class (Cars/Cats, easy; Mountain Dogs, hard — two visually near-identical breeds), plus 10,000 mosaics covering all 1,000 ImageNet classes.

## How they did it

The mosaic construction is inherited: because there is no per-pixel truth, the paper substitutes a coarser claim — with a model that can separate the classes, positive feature importance for class *C* should land inside the quadrant(s) labelled *C*. Each pixel is then counted into one of four cells: positive importance on a target quadrant (true positive), positive importance on another quadrant (false positive), negative importance on a target quadrant (false negative), negative importance on another quadrant (true negative). Negative importance means the pixel pushes away from the target class, so the construction presupposes a signed map. Those counts fill a confusion matrix, and six standard classification scores — sensitivity, specificity, false-negative rate, false-positive rate, accuracy, F1 — are read off it alongside the original precision (the Focus score). Maps are max-scaled into [−1, 1], which the authors say leaves the zero point and therefore the metrics unchanged. Only the four signed methods (B-cos, Integrated Gradients, LRP, SHAP) can be scored on all six; the unsigned methods — LIME, Grad-CAM, Grad-CAM++, SmoothGrad — can only be scored on precision.

Reliability is then borrowed from psychometrics. **Inter-rater reliability**: treat each image as a rater that ranks the eight methods by one metric, and compute Krippendorff's α over those per-image rankings — α near 1 means every image orders the methods the same way, α near 0 means the orderings are random, so a score that ranks methods stably from image to image is the one safe to choose methods with. **Inter-method reliability**: compute Spearman's ρ between per-image metric values produced by two different attribution methods, asking whether the same mosaics are consistently hard or easy to explain regardless of which explicator is used. No fine-tuning: to keep pretrained models honest the corner-case datasets are built from ImageNet classes only, which is why both top-1 and top-5 accuracy are reported for every mosaic set. Every metric is shown as a violin plot rather than as a mean, so the spread over images is visible alongside the central value.

## What counts as an explanation here

A saliency map, i.e. a dense per-pixel importance field for one predicted class, with no claim about mechanism, necessity or completeness. The paper's real object of study is one level up: the **score that grades such maps**, and the reliability of that score as a measuring instrument. Explanations are explicitly partial, and the authors are unusually candid that the whole arrangement is layered — methods explain models, metrics explain methods, reliability statistics explain metrics, and no layer has a ground truth to be checked against.

## How they judged success

Two reliability statistics, each with a stated interpretation floor: Krippendorff's α for per-image method-ranking agreement (1 = perfect, 0 = chance-like) and Spearman's ρ for per-image agreement between attribution methods under a fixed metric. Benchmarks: two constructible corner cases where the expected answer is stated in advance (Cars/Cats should score near perfect, Mountain Dogs near random) and full ImageNet as the realistic case. Accuracy of the backbones on each mosaic set is reported as the control that the mosaic assumption is not trivially broken. Hyperparameters for the two sample-based methods are listed (LIME: 1,000 samples; KernelSHAP: 1,500 samples, 56-pixel superpixels ≈ 8×8 per mosaic); everything else ran at defaults. Runtimes are reported as the practical side of the benchmark rather than as a claim.

## What they found

**Corner cases behave as predicted.** Precision on Cars/Cats is high for nearly every method and collapses on Mountain Dogs, with ImageNet in between — the direction the construction was designed to produce, which is the paper's evidence that the metrics track *something*. The paper attributes the corner-case accuracies' own inversion (Mountain Dogs top-1 in the 0.42–0.49 range against Cars/Cats at 0.27–0.175 for ResNet50, Tables 2–3) to all four quadrants of a Dog mosaic belonging to one of the two target classes, so the model needs only introduce the shared breed look rather than pick a quadrant — a reminder that a high accuracy on a hard corner case is not evidence the mosaic premise held.

## Limits and open problems they name

The construction's own assumption can be violated: when the quadrants really are near-indistinguishable (Mountain Dogs) the "evidence belongs to its own quadrant" premise fails, which is why that set's precision α falls to 0.24–0.25. A confound they name themselves: when a class's images share a background that only that class has, the metrics will reward a map that simply finds the background — the score cannot tell a robust explanation from a model bias. Random mosaic assembly may draw images that are unusually easy or hard together, and they suggest repeating mosaic generation to average this out. B-cos was trained with different weights and activations from the others, which weakens the direct comparison. The structural limit they state most plainly: the metrics say nothing about the visual quality of a map, only about whether its mass is on the right side of a mosaic border. Nothing in the paper is a ground truth at the level anyone actually wants.

## What we take from it

**(1) Reliability is a measurable property of an evaluation instrument, and the folder has never measured it for any of its own scores.** Krippendorff's α over per-item rankings and Spearman's ρ between two explications are two cheap checks that answer a question our circuit and feature scores never answer: if we rerun the grading on a different slice of the same distribution, do we get the same ranking of the things being graded? The α here also carries an admission that softens every ranking in the folder — it measures whether the *order within one metric* is stable, not whether two metrics agree, and the paper's own eye-check says metrics usually disagree with one another.

**(2) Reading a confusion-matrix score requires knowing which cells a method can fill at all.** The signed/unsigned split is not an implementation detail: only B-cos, Integrated Gradients, LRP and SHAP produce negative importance, so only they can be scored on specificity, false-positive rate and accuracy, and the remaining four are gradeable on one number. Any of our own explanation measures built on the same four-cell arithmetic inherits this restriction, and the paper's numbers show how much it matters — a map that emits almost no negative importance looks excellent on precision and catastrophic on specificity at the same time (B-cos on ResNet50/ImageNet).

**(3) Two reliability statistics, two different questions, and the paper's second one produces the sharper finding.** Inter-rater α asks whether a metric orders a fixed set of methods the same way from image to image; inter-method ρ asks whether two methods agree about which images are hard. On the realistic set (ImageNet-like variety) ρ is mostly absent — the highest is about 0.54 — so "this image is hard to explain" is not a property the methods share, and a ranking of methods built from a handful of curated examples is a ranking of those examples. Our own per-item scores have this exposure and we have never printed a between-method correlation for them.

**(4) The mosaic is a manufacturable ground truth and its price is stated openly: the geography, not the pixels, is the truth.** The construction needs no synthetic images, no injected features and no fine-tuning — just assemblies of real photographs whose class membership is placed by hand — and it yields a full confusion matrix from unlabelled data. That is the cheapest crafted-truth recipe in the folder so far; the price is that only the coarse "mass on the correct side" claim is ever verified, and the paper says so explicitly.

## Tags

unit: feature
form: description
method: other
eval: faithfulness | benchmark
goal: evaluation-of-methods
