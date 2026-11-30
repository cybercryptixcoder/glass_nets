# Targeted Recovery of Weight-Space Mechanisms From Neural Networks

- **Key:** arxiv-2607.13047
- **Authors / organisation:** Antoine Vigouroux (MATS); Lee Sharkey (Goodfire)
- **Date:** 2026-06-19
- **Link:** https://arxiv.org/abs/2607.13047
- **Kind:** paper
- **Read from:** full text (arXiv HTML v1; abstract, S1-5 including Discussion and Related Work, the full reference list, appendices A-F — Equation 1 and the adversarial-ablation objectives, the TMS-5-2-id worked example, the five named reasons two decompositions disagree, the FLOPs accounting rule, the redundant-mechanism probe with its positive-control toy model, and every hyperparameter table)
- **Relevance to us:** 3 (central)

## What they wanted, and why

Parameter decomposition (PD) is the weight-side branch of interpretability: instead of annotating activations, it splits each weight matrix into rank-1 subcomponents that are supposed to add up to the original weights, each performing one functional role, with a jointly trained network deciding which subcomponents are causally active on which inputs. The published full decomposition of a 4-block, 28M-parameter transformer is the largest that exists, and reaching a frontier model would need orders of magnitude more compute with nothing to check the result against. Their question is whether the framework can be used on a *slice* of behaviour instead of the whole model — and whether a slice decomposition is still faithful enough to support editing. The larger goal is narrow-scope interpretability at scale: localisation, unlearning and editing of a chosen behaviour before full-model decomposition is affordable.

## What they studied

Toy models (the Toy Model of Compressed Computation and the TMS-5-2-id superposition toy), then three transformer language models trained on The Pile: a 4-block model with 28M non-embedding parameters (the one with a published full decomposition), a second 4-block model decomposed against CSS code, and a 12-block model with 85M non-embedding parameters, which they describe as GPT-2-small-sized. The unit of analysis is the **rank-1 subcomponent** of one weight matrix — an input direction and an output direction — plus a **full-rank catch-all** per matrix holding everything the targets did not activate. No neurons, heads or features are the unit here; the unit is a weight-space rank-1 mechanism.

## How they did it

They train the PD model on two streams simultaneously: a small target set (two three-token prompts, or a CSS-only slice of the Pile with comments stripped) and a non-target stream drawn from the Pile. On target batches only the rank-1 subcomponents may reconstruct the network's outputs: the residual matrix between the original weights and the sum of subcomponents is declared a full-rank catch-all and is adversarially ablated, at levels chosen by projected gradient descent, to force the slack out of it. On non-target batches the catch-all is always fully on, and inactive subcomponents are ablated adversarially as in earlier PD variants, so the subcomponents that do fire on targets must not disturb other inputs. The importance-minimality penalty is applied to both streams, so any mechanism firing only on non-target data is pushed into the catch-all and not counted as a component. The causal-importance network is a small MLP for the prompt experiments and a two-block transformer for CSS. They validate with three checks: comparison against known toy mechanisms, cross-seed agreement of matched subcomponents, and coherence of decompositions over nested target sets. Two interventions serve as end-to-end tests: ablating subcomponents, and swapping the output directions between two prompt-specific subcomponents while rescaling by their inner activations.

## What counts as an explanation here

A **weight-space decomposition** — a list of rank-1 mechanisms per matrix plus a catch-all, each with a causal-importance score over inputs, which is meant to be a faithful (not complete) account of the computation on the target slice. Faithfulness has a precise, testable meaning here: the network's outputs are printed as unchanged for any hybrid of original and ablated matrices, under adversarial rather than mean ablation. It predicts something operational: which single components can be removed or rewired with a bounded effect elsewhere. It is explicitly *not* a complete description of the model, and the authors say the slice decomposition is not the full decomposition restricted to a slice.

## How they judged success

Toy ground truth (does the recovered mechanism equal the planted one); reconstruction measured as KL divergence between the original and decomposed model's next-token distributions, with a causal-importance L0 norm and mean adversarial KL printed for the CSS run; cross-seed cosine similarity of matched U and V vectors against a null distribution built from an untrained, randomly initialised decomposition; coherence of nested-target decompositions (how many of the joint set's subcomponents appear in the single-prompt decompositions); downstream behaviour of a components-only submodel on CSS versus other languages; worst-case side effects measured as the 99th-percentile KL over more than 100k tokens of generic Pile data with sequences containing the target prompts excluded; and, for the redundancy probe, a comparison of KL increase when a component is ablated in the full model versus in the bare components-only circuit.

## What they found

On the toy model, targeting three of a hundred input features recovers exactly those three mechanisms, needs as few as five subcomponent slots where the full decomposition needs a hundred, and converges in roughly 500 optimisation steps against roughly 2,500. On the 4-block transformer, the two prompts' joint decomposition yields 77 subcomponents of which 69 strongly match one or both single-prompt decompositions — 18 shared with the numpy set, 19 with the pandas set, 32 apparently used by both. Cross-seed agreement is strong, with input directions especially stable and the U vectors of attention Q and K matrices the least, which the authors read as residual drift. The CSS-only decomposition uses about 7 per cent of the published decomposition's FLOPs, recovers 1,638 subcomponents against 9,972, and matches or exceeds the published reconstruction accuracy (mean adversarial KL 0.45, causal-importance L0 89.6). Run as a standalone model it stays close to the original on CSS (KL around 0.6) and collapses on every other language (KL at least 2), falling back to a single dominant token. In the 12-block model, 248 subcomponents (about five per matrix) split cleanly into numpy-only, pandas-only and both, with the fourth quadrant empty because everything else lives in the catch-all; ablating the prompt-specific ones suppresses either completion while other sequences diverge by less than 10^-2, and the swap makes the model import numpy as pandas and vice versa, with most Pile tokens unchanged below 10^-1. The naive decomposition without the non-target stream reconstructs the targets just as well and has heavy off-target side effects when ablated.

## Limits and open problems they name

The slice subcomponents are not the full-data subcomponents: they are only defined in the part of activation space the target data spans, so target selection is now a load-bearing hyperparameter. The editing case study is a deliberately easy one — short, token-specific memorised sequences — and the authors expect world-knowledge editing to need more engineering. Redundant mechanisms are the sharpest concern: when a behaviour is implemented more than once, the minimality loss will keep a subset, and in this method the rest go into the catch-all and are effectively lost, so unlearning could leave a hidden copy behind; their probe is preliminary and finds the redundancy toy model missing many attention subcomponents and preliminary evidence that the CSS decomposition misses some. The largest model is still GPT-2-small-sized. Also unaddressed in what I read: no randomization or seed sweep for the intervention results beyond the two-seed consistency check.

## What we take from it

A **framing**, and it is the one our predictive model most needs from the weight side: a partial decomposition is well-posed only if everything outside the slice is accounted for explicitly rather than left free. Their catch-all is precisely the device that makes "explain this behaviour" a bounded claim — without it, rank-1 components fit on a narrow target are arbitrary in the orthogonal directions and their ablations are unpredictable elsewhere, which is a general warning for any trimmed weight model we build. A **measure**: worst-case (99th-percentile) divergence on out-of-slice data, with in-slice sequences excluded, is a better side-effect statistic than a mean because it is the number an editor actually cares about. A **test** we should borrow: swapping output directions between two matched mechanisms and rescaling by inner activations is a stricter faithfulness check than ablation, because the optimisation never targets it. And a **warning** that lands directly on our goal: redundancy plus a minimality objective means a decomposition can be faithful and still incomplete, so "the mechanism" recovered may be one of several copies — any prediction we make about a component being *necessary* inherits this caveat.

## Tags

unit: weights
form: decomposition | replacement-model
method: decomposition | weight-analysis | ablation | training-interpretable
eval: prediction/simulation | ablation | downstream-task
goal: understanding | control/editing
