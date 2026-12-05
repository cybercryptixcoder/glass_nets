# Linear? Representation? Hypothesis?

- **Key:** arxiv-2612.06321
- **Authors / organisation:** B. Heinzerling and co-authors (signature and affiliations not read from the fetched page; code repository is linked in the paper)
- **Date:** 2026-12
- **Link:** https://arxiv.org/abs/2612.06321
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

The phrase "linear representation hypothesis" is used across probing, sparse autoencoders and activation steering as if it named one thing, while the studies invoking it test quite different properties of a network. The authors want to split the label into separately testable claims, give each a criterion, and then ask which claims the published evidence actually supports. Their larger goal is a cumulative account of representation: knowing which experiments establish decodable information, which establish activation geometry, and which establish that the model uses the information in its computation. A second goal is to demonstrate the distinctions in one controlled setting, where the target has known structure.

## What they studied

Thirty published studies of representation in networks, and then a number of open-weight models in their own experiments — Llama 3, Llama 3.1, Llama 3.2 in two sizes, OLMo 2 and OLMo 3, GPT-OSS and Qwen3.6 (eight checkpoints in total). The unit of analysis is never the whole model: it is a linear probe, a direction, a subspace, or a linear map fitted to an activation site, and the target property is a number and its categorical attributes (magnitude, parity, digit count, divisibility, and a set of related binary and multiclass labels read off number tokens in addition and classification prompts).

## How they did it

First a conceptual decomposition, then an evidence audit, then experiments.

The decomposition separates how "linear" is meant (a direction, a subspace, or a decoder that is itself linear) from how "representation" is meant (decodable information, preserved relational structure, or use in computation), and lays out seven claims: decodability, efficiency of the probe, robustness across repeated analyses, invariance across contexts that preserve the target, structural correspondence to relations among target values, necessity, and sufficiency — with sufficiency rated twice, once for behaviour under an edit and once for whether the proposed mechanism explains ordinary computation.

The audit assembles thirty studies (eleven drawn by citation rank from an exact-phrase search over full text, nineteen added to cover the categories), groups each under the claim it is used for, and grades evidence per claim on a three-level scale with a direction, recording which claims each study left untested.

The experiments fix one activation site — a layer of Llama-3.1-8B at the last digit of an operand — and one target family. Values are split so that test values never appear in fitting. Probes of four kinds are fitted to the same activations: ridge regression, partial least squares, a ten-dimensional sine–cosine "circular" regression, and a circular classifier. Invariance is measured by keeping the values fixed and varying the prompt template, fitting separately per template, then reading both the angle between the fitted directions and the error of one template's probe on another. Necessity is measured by fitting a rank-41 subspace to twenty number properties at once and deleting its component from the activation, against a control subspace of identical rank fitted to shuffled labels. Sufficiency is measured by editing the activation so that a probe's prediction equals the target's code and asking whether the model's output changes as predicted, against three controls: a norm-matched random direction, a shift between the centroids of the source and target activations, and replacement with an actual target activation. A final variant builds the edit from a joint linear predictor that takes the activation together with the source and target labels for every property.

## What counts as an explanation here

Not a model of the network — a taxonomy plus an assessment protocol. The product is seven claim types with criteria, a table of what the literature has and has not shown for each, and a demonstration that the claims come apart empirically in one setting. It is explicitly partial: each claim is a property of one candidate representation at one site under one evaluation distribution. The one predictive object the paper builds is a linear predictor from an activation plus labels to an edit that moves the model to a requested output; it predicts an intervention's effect and is judged by whether the intended output appears.

## How they judged success

Per claim: probe accuracy on held-out values (balanced accuracy, coefficient of determination, mean absolute error); probe complexity at matched error (number of components or effective degrees of freedom) and online description length in bits per label; cosine agreement between directions fitted under different templates, and error of a probe transferred to a different template; behaviour change under subspace deletion against a same-rank shuffled-label control; and for edits, the fraction of cases showing the predicted output, against random, centroid-shift and activation-replacement controls. Uncertainty is reported as bootstrap intervals that resample prompts while holding the fitted probes or bases fixed.

## What they found

Decodability is well supported and empirical structure is not implied by it. All four probe kinds reach a coefficient of determination above .99 on unseen values, yet the scalar probes' mean absolute error sits around nine to ten while the circular probes' sits near one to one-and-a-half — so a linear read-out is compatible with a curved arrangement of the activations, and the helix reading the authors offer traces that curve in the probe outputs.

Efficiency depends on the probe family and the axes are not on one scale: description length favours the circular probes, and the ordering they obtain is different from the ordering by mean error, which the authors report rather than resolve.

Invariance fails where decodability succeeds. Keeping values fixed and changing only the wording of the arithmetic prompt, the directions fitted per template agree with cosine values from about one half to under four fifths, and a probe transferred to a neighbouring template has roughly four times the error it has at home. Aligning the mean activations across templates shrinks but does not remove the gap.

Necessity is strong for the task the subspace was fitted on: deleting the property subspace drops addition accuracy from every prompt correct to about one in seventy, against roughly four in five for the shuffled-label control, and it also hurts subtraction and copying while leaving parity and comparison untouched.

Sufficiency is where the account breaks. A direction fitted for parity, added at the query numeral, produces a self-contradictory answer (the numeral kept, its stated parity flipped) in all but seven of a hundred cases against three for a random direction of the same size; a parity direction fitted on the addition template produces none despite decoding perfectly there. Editing an operand so that a probe predicts the code for ten yields no correct counterfactual sum with any probe kind, while the centroid-shift and activation-replacement controls get the intended sum in more than ninety-nine cases in a hundred. Summing edits predicted separately for each of the twenty properties also fails. A joint linear predictor over the activation and both label sets, given the same subspace whose deletion broke addition, reaches the intended sum in about four cases in five.

## Limits and open problems they name

The framework is offered as likely incomplete: composition and nonlinear interaction between linear representations are untouched, and a set of individual directions gives only part of the story of how several combine. Choices of target property, candidate representation and evaluation distribution are hard to justify for concepts less sharply defined than numbers, and they constrain cross-study comparison. The evidence ratings were drafted with language-model help, checked against sources, and adjudicated with model assistance, with no measured agreement between independent human coders. The experiments cover one site and one family of concepts; the transfer and control patterns are untested elsewhere, and the geometric reading is derived from probe outputs rather than from a determined activation geometry. Bootstrap intervals resample prompts at fixed fits and so exclude refit variance; transfer rests on a single split of values. One edit comparison varies the predictor inputs, the training target and the edit size together, and a separate search that selected edits by the requested sum reached high accuracy even with shuffled labels and without property labels at all, which the authors print.

## What we take from it

A vocabulary and a checklist. For our white-box program the entry is most useful as a naming scheme: any claim we make about an internal object is one of seven things, and the section that would otherwise say "the probe works" becomes a row saying which claims were tested and which were not. The experiments supply the two controls we need most — the same-rank shuffled-label subspace for deletion, and the centroid-shift or actual-activation replacement for editing — because they show that a failed edit can be a failure of the edit rather than evidence against the representation. The paper's central negative result is the one to build on: an edit that matches the probe's code perfectly can leave the component that decides the output untouched, so matching a predicted code is not evidence that the model used it, and the honest test of an intervention is whether it produces the intended behaviour, not whether it lands on the measured direction.

## Tags

unit: direction
form: probe
method: probing
eval: ablation
goal: evaluation-of-methods
