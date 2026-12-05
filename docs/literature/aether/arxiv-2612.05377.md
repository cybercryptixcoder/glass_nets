# Whose Taste Is It Anyway? How Visual Preference Models Represent Individuals

- **Key:** arxiv-2612.05377
- **Authors / organisation:** Selin Dursun, Mian Irtiza Aftab, Safi Ullah, Dünya Baradari, Pattie Maes; Augmentation Company (San Francisco), Information Technology University (Lahore), MIT Media Lab
- **Date:** 2026-12-03
- **Link:** https://arxiv.org/abs/2612.05377
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 2 (useful)

## What they wanted, and why

Image scorers and rankers are normally trained on many people's judgments at once, and a crowd ranking is a useful but incomplete reference: agreement with a crowd does not mean a system represents one person. The authors want to know what a *taste profile* — the thing retained about an individual — actually preserves, and they suspect that the answer depends as much on how the profile was built as on the person. The larger target they name is a "visual preference twin", a representation maintained through interaction with its owner and which the owner can inspect and correct. Before any of that, they want the measurement to be honest: accuracy on a person's choices, benefit over a population reference, and repeatability of the fitted profile are different achievements and are routinely conflated.

## What they studied

Recorded human judgments only — no new participants were recruited. Two public collections: PAMELA, roughly seventy thousand aesthetic ratings from a few hundred people on several thousand AI-generated images, rated one image at a time; and TASTE, professionals ranking four generated design candidates for a supplied brief and evaluation criterion, analysed as designer-by-criterion units rather than as independent people. The unit of analysis is the **fitted profile**: a single direction in a frozen image-embedding space, learned from that person's own ratings, whose projection scores a new image. A companion exploratory study looks at profiles written in natural language by a vision-language model. Nothing here is a network-internals study; the "representation" is a pre-computed image embedding plus one learned vector per person.

## How they did it

Images are encoded once with a frozen vision-language embedding model, so the only thing that varies per person is the direction. For a participant, that direction is a rating-weighted sum of their centred image vectors, normalised. On one collection the predictor blends the personal score with a crowd score, and the blend weight is chosen on training-only validation; a *generic-quality* control swaps the person's ratings for other people's ratings of the same images so that the contribution of the individual's own labels can be isolated. Benefit is the paired difference in pairwise-choice accuracy against the same population reference. Repeatability is measured as the cosine between directions fitted to two different halves of the same person's judgments — a resampling measure of the fitted object, explicitly not a test–retest measure of the person. A third analysis regroups **the same** training images and the **same** ratings into sets of four, either drawn at random or drawn from a narrow window of nearest neighbours in embedding space, and re-fits the direction from within-set contrasts while holding the test images fixed. A fourth, exploratory study gives a vision-language model the correct person's rated images, or a profile synthesised from them, and scores held-out pairs against wrong-person and non-personalised controls.

## What counts as an explanation here

A one-dimensional direction per person, plus (in the exploratory arm) a short written description. It is deliberately partial: the authors call it what the person's own evidence *adds* over a population reference, and the paper's whole point is that the profile is a measurement taken through a particular procedure rather than a fact about the person. It predicts: given a new image pair it says which one the person will prefer, and that prediction is scored against held-out choices. What it does not do is explain why, or say what part of an image drives the person's answer — the embedding is frozen and unexamined.

## How they judged success

Pairwise accuracy on held-out judgments, computed per person then aggregated; personalisation benefit in percentage points over a specified population reference; and repeatability as a split-half cosine of fitted directions. Uncertainty by bootstrapping people (or designer clusters), keeping each person's repeated splits together. Controls: generic-quality model, wrong-person donor profile, non-personalised judge, and matched numerical references for the written-profile arm. Robustness sweeps replace the image encoder and the prediction method. A negative-control audit confirms that perturbing the held-out labels leaves audited fitted quantities unchanged for every participant.

## What they found

Personal histories help, by a modest but robust margin: about five percentage points of pairwise accuracy over the crowd on the first collection, with a positive gain for the overwhelming majority of the tested people, and a smaller gain on the designer collection under a different kind of reference. Benefit is uneven — a handful of people gain nothing on the first collection and a larger minority fail to gain on the designer collection. Repeatability of the fitted direction is positively associated with benefit when measured retroactively, but the association collapses when only a short history is used to anticipate the benefit: the tested score-only predictor of benefit generalises worse than the mean, and people scoring lowest on repeatability frequently still benefit. The finding the authors treat as the paper's sharpest is the regrouping experiment: with identical images, identical ratings and an unchanged test set, tightening the comparison sets **lowers** both repeatability and accuracy — the instability it produces is a property of how evidence was organised, not of the person. Written profiles do carry person-specific information (correct-person beats wrong-person and non-personalised by about five points), but neither describing images first nor explicitly organising the profile by domain produces a detectable improvement, and no written profile arm beats a matched numerical direction.

## Limits and open problems they name

The whole first collection's evaluation lives inside a catalog in which other people have already rated the test images, and feature centring uses that same catalog, so the headline gain is crowd-assisted prediction and not prediction for unrated images; the own-ratings diagnostic, the one available without a crowd, was not associated with benefit. The participants are not a random sample — depth thresholds keep unusually prolific raters. Every result is retrospective: the short-history study is an offline replay, the regrouping experiment reorganises already-recorded ratings so the mechanism is an interpretation rather than an isolated effect, nobody's test–retest consistency was measured, and every outcome is agreement with a recorded judgment rather than effort, trust or whether anyone wants the system. The written-profile study is one model configuration, one split, two image domains. The project also began from a hypothesis it no longer reports as confirmed, and the authors say the final analysis set is not fully preregistered.

## What we take from it

Three things. **A measure and its trivial control:** split-half agreement of a fitted object is cheap and looks like a reliability statistic, but it is a property of the evidence organisation and the procedure, so any repeatability number we publish should be quoted beside the design choices that produced it, plus the observation that a repeatable object can be useless. **A warning about neighbourhood retrieval:** the failure mode here is exactly the one a nearest-neighbour read-out invites — retrieving companions near a target in embedding space yields near-parallel contrasts, so the directions you recover from them cannot be told apart along the dimension that actually distinguishes them, and both repeatability and accuracy drop with no measurement error having been introduced. **A framing for our per-site read-outs:** accuracy, benefit over the reference, and repeatability answer three different questions and must be reported as three numbers; and a reference used to define "departure from the crowd" is a design choice that must be named, because the diagnostic's association swings from clearly positive to indistinguishable from zero depending on whether the reference was subtracted.

## Tags

unit: feature
form: direction
method: probing | weight-analysis | other
eval: prediction/simulation | ablation | benchmark
goal: understanding | evaluation-of-methods | science
