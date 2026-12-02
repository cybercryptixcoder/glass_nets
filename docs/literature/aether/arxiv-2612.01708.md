# Noise Stability Predicts Which Face Images Are Easy to Attack: A Benchmark of Fragility Estimators Across Face Recognizers

- **Key:** arxiv-2612.01708
- **Authors / organisation:** Alexander Apartsin (Holon Institute of Technology) and Yehudit Aperstein (Afeka Tel Aviv Academic College of Engineering)
- **Date:** 2026-12-01
- **Link:** https://arxiv.org/abs/2612.01708
- **Kind:** benchmark
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Deployed face-recognition pipelines need, per image, a number that says how far an attacker can move that face before the recognizer changes its answer. Learned quality scores exist, but they are trained to predict recognition utility and are evaluated on error-versus-discard curves rather than on measured attacks. The authors ask a narrower and more falsifiable question: among thirteen candidate estimators, which one forecasts, for a single image, how much a fixed-budget attack will actually move it, and does that forecast survive when the estimator is computed on a recognizer other than the one attacked? The larger goal is an operational recommendation - an estimator a deployment can run without gradients, on a model it controls, and use to rank the images arriving at its gate.

## What they studied

Six face recognizers spanning three architecture families: four ResNet variants (ArcFace IR-SE-50, a CR-FIQA iResNet-50, MagFace iResNet-100, AdaFace IR-101), one Inception-ResNet (FaceNet VGG), and one Vision Transformer (AdaFace ViT-Base). Data are LFW (2,537 faces, 158 identities), VGGFace2 (2,980 faces, 150 identities) and XQLFW, a degraded re-cut of the same LFW photographs so identity and geometry are held fixed and only quality varies. All faces pass one RetinaFace detection and alignment pipeline at 112x112, which removes preprocessing as a source of difference between recognizers. The unit of analysis is a single probe image plus a recognizer; the outcome is a per-probe change in embedding similarity.

## How they did it

Every estimator is oriented so that a higher value means more robust. Five are perturbation probes computed on a chosen scoring recognizer: noise stability (mean cosine between the clean embedding and embeddings under eight Gaussian-noise draws), FGSM stability (one sign-gradient step), FaceQAN (the official implementation, ten starts and five steps), the input-Jacobian Frobenius norm via four Hutchinson samples, and a full PGD attack on the scorer as a reference. Seven are face image quality assessment (FIQA) methods - CR-FIQA, MagFace, SER-FIQ, eDifFIQA, CLIB-FIQA, FROQ and OFIQ, the ISO/IEC 29794-5 reference implementation - plus Laplacian-variance sharpness. Attacks are L-infinity BIM/PGD at budgets of a quarter, a half, one and two pixel units on the 0-255 scale, ten steps, with impersonation aimed at the nearest other identity in the scorer's own space and dodging measured against the probe's own leave-one-out identity centre. Black-box transfer uses MI-FGSM from a surrogate to a disjoint victim. The comparison is a partial Spearman correlation between estimator and attack outcome with the probe's starting position regressed out - starting proximity to the target for impersonation, genuine margin for dodging - so a score that merely tracks where the image already sits cannot earn credit. Six evaluation axes organise the benchmark: same recognizer, cross recognizer (thirty ordered pairs, identity-bootstrap intervals over 1,000 resamples), cross with quality covariates added as controls, within identity, dodging, and black-box transfer. Logistic regression on ranks predicts binary attack success under identity-grouped cross-validation.

## What counts as an explanation here

A per-image fragility estimate: one scalar per probe and recognizer, with no account of which pixels, features or units drive it. The paper's understanding is predictive rather than mechanistic, and the prediction is explicitly validated across models - a score computed on one recognizer is required to forecast the attack outcome on another, including across architecture families. The authors also give the estimator a first-order derivation: one minus noise stability estimates half the noise variance times the squared Frobenius norm of the embedding Jacobian, so the forward-pass score is a Monte-Carlo stand-in for the quantity a gradient-based Hutchinson estimator measures.

## How they judged success

Median partial Spearman correlation over the thirty ordered scorer-victim pairs, with 95 percent identity-bootstrap intervals from 1,000 resamples and paired intervals for estimator-versus-estimator differences. Controls are the starting-position conditioning, an added covariate set (sharpness, detector confidence, yaw, pitch, brightness and the MagFace feature norm), demeaning ranks within identity, a stratified re-check that does not assume a linear position adjustment, and a budget-to-success outcome (the interpolated budget at which the attack crosses the operating threshold) as an alternative to the gain. Robustness checks are a budget sweep, an Auto-PGD optimizer, an L2 norm variant, random impersonation targets, and exclusion of the one recognizer trained on the evaluation dataset. Attack gating is scored as relative reduction in effective success at a 20 percent clean recapture rate against a random gate, and the FIQA implementations are verified on the standard error-versus-discard protocol before use.

## What they found

Noise stability leads or is within 0.02 of the leader on every cross-recognizer axis, at a median partial Spearman of -0.68 on both LFW and VGGFace2, against -0.39 and -0.44 for the strongest FIQA method. Its cross-to-same ratio is 0.87 and 0.84, and the cells that cross architecture families are as strong as those within one. After the full quality-covariate control, noise stability keeps -0.56 and -0.59 while eDifFIQA falls to -0.17 and -0.15 and OFIQ to -0.20 and -0.14 - the strongest FIQA methods retain 30 to 50 percent of their unadjusted strength, the leading perturbation probes 83 to 90 percent. A single noisy forward pass already reaches -0.618, above every FIQA method, and eight draws give -0.676; the score moves by at most 0.03 across noise levels from 1 to 8 pixel units. Attack success is dominated by position, not by fragility: starting proximity predicts impersonation success at AUROC 0.949 to 0.992, and a defender-side noise stability adds only +0.003 to +0.029 to that. Among clean-accepted probes, dodging success falls from 27 percent in the least stable fifth to 4 percent in the most stable on LFW. A 20 percent recapture gate on MagFace or FaceQAN removes 62 to 78 percent of white-box dodging, but an attacker who optimises against the gate passes 99.9 to 100 percent of probes and recovers essentially its ungated success.

## Limits and open problems they name

Digital L-infinity attacks on 1:1 comparison only, with galleries of 150 to 158 identities; physical attacks, query-based attacks, transfer with input diversity and adaptive transfer attacks are named as extensions. The recognizers share partly overlapping training data, so within-family and cross-family cells are reported separately rather than pooled. The learned fragility predictors are trained on the benchmark faces themselves. The adaptive-attack study is a 1,000-probe subset at a single budget and covers only a noise-stability gate and a MagFace gate. Where the attack saturates - impersonation succeeds on every probe from a budget of two pixel units on four of the recognizers - no per-image score can rank anything, and every estimator's correlation collapses to between -0.10 and +0.15 at budget eight; the paper reports this rather than correcting for it, and offers the budget-to-success outcome as the measure that still works.

## What we take from it

- **A format for the check we have been missing.** A pre-intervention quantity, computed forward-only from the model being explained, is scored against the realised size of a named intervention on held-out units, with the prior predictor partialled out. The transcript's version: predict the magnitude of an intervention per input, regress out the trivially predictive covariate (here, starting position), and report the partial rank correlation over paired model-target cells with identity-grouped bootstrap intervals.
- **The cross-model requirement is the strongest single discipline in the paper.** An estimator that only ranks its own model's inputs is cheap to produce and nearly worthless; the 0.87 and 0.84 ratio of cross- to same-recognizer strength is the number that tells you the score measures something about the input rather than something about the scorer.
- **A covariate control that can kill a score**: adding five measured quality covariates takes the best learned FIQA method from -0.44 to -0.15, a result we should expect of any readout that turns out to be tracking a surface property.
- **A caveat about gating and adaptivity**: a threshold on a score is an attack surface, and the paper demonstrates a 99.9 percent pass rate against an attacker who targets it.
- **A warning about saturation**: correlations measured where the outcome is pinned at its ceiling are not measurements of anything, and the paper's budget-eight numbers are the demonstration.

## Tags

unit: whole-model
form: probe
method: other
eval: prediction/simulation
goal: evaluation-of-methods
