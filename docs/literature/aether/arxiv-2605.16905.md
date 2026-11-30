# AIM: Adversarial Information Masking for Faithfulness Evaluation of Saliency Maps

- **Key:** arxiv-2605.16905
- **Authors / organisation:** Chia-Ying Hsieh, Hsin-Yuan Fang, Chun-Shu Wei; National Yang Ming Chiao Tung University
- **Date:** 2026-05-16
- **Link:** https://arxiv.org/abs/2605.16905
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why
The standard way to test whether a saliency map is faithful is to delete the features it ranks highly and watch accuracy fall: if the map is right, the fall should be steep. The authors argue that this measured fall is partly a property of *how* the deletion is done rather than of the explanation. Setting a region to zero can push the input off the data distribution, and interpolating a plausible replacement can smuggle predictive information back in through the shape or content of what is written. Their goal is an evaluation procedure in which the replacement operator is a control variable rather than an unexamined assumption, and a set of diagnostics that can say which operator is leaking. This is a step toward being able to compare explanation methods across modalities on a footing that does not depend on the masking artifact.

## What they studied
Nine classification datasets across three modalities: three EEG datasets (motor imagery, event-related responses, steady-state visual evoked potentials), three audio datasets (spoken digits, environmental sounds, complex acoustic scenes), and three image datasets (OxfordPet, ImageNet, a brain MRI set). Models are small-to-mid CNN families — ResNet-50, EfficientNet-B0 and RepVGG-B0 for images; waveform and spectrogram audio nets; EEGNet, SCCNet and an interpretable CNN for EEG, trained per subject. The unit of analysis is the input feature as the saliency method defines it — spatial region, waveform or time-frequency element, and EEG channel, time window or frequency band.

## How they did it
Every explanation method contributes a ranking of input features. The evaluation walks masking ratios up from 5 per cent to 50 per cent in the two complementary orders — most relevant first and least relevant first — and records the accuracy curve for each. What differs between the three operators compared is only the value written into the masked positions. Zeroing writes a constant. The mid-tier baseline reconstructs the region from its neighbourhood: a Laplacian-style spatial filter for channels and pixels, a degree-three polynomial fit to the surrounding power spectrum for EEG frequency bands, and a fractional Brownian bridge conditioned on three anchor points for time intervals — each designed to keep the input in-distribution while destroying the masked content. The proposed operator instead runs a ten-step PGD attack on each input to build a full adversarial counterpart, and then copies adversarial values into exactly the saliency-selected positions, leaving everything else untouched. Its perturbation radius is set so that masking *all* features drives accuracy to roughly chance. Faithfulness is then summarised by three normalised areas over the curves, and operator reliability by three further diagnostics: the area between curves under a random attribution (which should be zero if the operator has no ordering bias of its own), the standard deviation of each metric across datasets and models, and the Spearman correlation between the method rankings produced under the two complementary orders.

## What counts as an explanation here
A saliency map — one scalar per input feature — plus a ranking it induces. Nothing about internals, no circuit, no dictionary. The object the paper actually contributes is not an explanation at all but a *measuring instrument*: a replacement operator plus a reliability diagnostic, and it is explicitly partial in scope — it grades how well a map's ordering tracks the model's reliance, not what the model computes.

## How they judged success
Four measures: AOC (degradation under most-relevant-first masking), ABC (the gap between the two orders), AUC (preservation under least-relevant-first), all normalised by the accuracy range between the clean input and the fully masked input. Reliability is judged by random-attribution ABC closeness to zero, by cross-configuration standard deviation, and by Spearman rank correlation between the two orders, with the counts of configurations won summarised in a table. Results are reported as mean and standard deviation aggregated across datasets and models, per modality and feature domain. EEG decoders are trained under five random seeds and repeated per subject.

## What they found
The explanation method judged most faithful changes with the masking operator in every one of the six domain rows — for images the adversarial operator picks SmoothGrad-CAM++, while interpolation and zeroing both pick plain Grad-CAM; for audio waveforms the adversarial operator picks the unsigned gradient and both baselines pick Integrated Gradients. The authors read that disagreement as the central evidence that masking is not neutral. On the reliability diagnostic, the adversarial operator's random-attribution ABC is the lowest of the three in five of the six domain tables — image `.000`, audio waveform `.003` level with zeroing, audio spectrogram `.001` against `.088`, EEG spatial `.001` against `.046`, EEG temporal `.003` against `.126` — and it wins the most configurations on the ranking-consistency table (30 of 48 overall; audio 8 of 12, EEG 17 of 27, images 5 of 9). The one place a baseline is strictly better is EEG spectral bands, where the interpolating baseline prints `.002` against the adversarial operator's `.003`, with the standard deviation an order of magnitude larger than the gap. The signed-versus-unsigned analysis is a separate finding with a clean mechanical demonstration: taking absolute values of a sinusoidal saliency signal halves its apparent period and introduces a higher harmonic, so unsigned attributions can distort spectral interpretation even when they help on temporal signals.

## Limits and open problems they name
The authors are explicit that the coverage is narrow: dataset scale, model diversity and modality range are all limited, no transformer or foundation model is tested, and the relative ordering of the three operators may depend on dataset characteristics and model robustness. They call for larger datasets, broader model families and, notably, controlled synthetic settings with known ground-truth relevant features. The frequency-correction analysis on the steady-state potentials is labelled a diagnostic only, not a solution.

## What we take from it
Two things, and the first is directly portable. The random-attribution test is the cheapest sanity check in this folder's literature and it should be standard in anything we build: an explanation that ignores the input should score exactly zero, and any measurement pipeline that gives it a non-zero score is measuring itself. Applied to probes rather than saliency maps, this becomes a null-explanation baseline for every intervention experiment we run. The second is the framing: the operator is a variable in the experiment. When we patch activations, the choice of what to patch *in* — zero, a mean, a resample from a donor, an adversarial value — is doing as much work as the choice of what to patch *out*, and this paper shows the effect is large enough to reorder the conclusions.

## Tags
unit: whole-model
form: description
method: ablation, other
eval: ablation, benchmark, faithfulness
goal: evaluation-of-methods
