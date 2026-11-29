# On the Limits of Steering Vectors for Preference-Aligned Generation

- **Key:** arxiv-2607.01802
- **Authors / organisation:** Melanie Subbiah, Zara Hall, Kathleen McKeown; Department of Computer Science, Columbia University
- **Date:** 2026-07-02
- **Link:** https://arxiv.org/abs/2607.01802
- **Kind:** paper
- **Read from:** full text (arXiv HTML v1: abstract, S1-S6 including the named Limitations section, the complete reference list, Appendix A's 39 trait definitions and Appendix B's four composition methods with their equations; 48,184 chars / 928 lines). Figures 3-5 were not inspected as images - only their captions and the prose that restates them - so every number below is a table cell or an explicit sentence.
- **Relevance to us:** 3 (central)

## What they wanted, and why
Activation steering is sold as a cheap, training-free way to shape a model's behaviour, but most of the supporting evidence comes from a handful of traits (helpfulness, refusal, a few personas) applied one at a time. The authors ask what happens when steering has to work the way an alignment tool actually would: across many traits at once, on tasks other than the ones the vectors were extracted from, and with several vectors active together. The larger goal is to know whether a mean-difference direction is a general-purpose control knob or a setting-specific artefact. The answer they reach is mostly the second, which makes this a limits paper rather than a method paper.

## What they studied
Two instruction-tuned open models of similar size, Qwen2.5-7B-Instruct and Llama3.1-8B-Instruct. The traits come from the PLUME writing-personalization benchmark: summarization preferences spread across five source domains (news, forum posts, encyclopaedia, paper abstracts, movie reviews) and email preferences across four more (personal advice, paper reviews, paper summaries, paper tweets), four traits per domain. In total 36 vectors are stated in the introduction as the study's scale, while Appendix A lists 39 trait definitions - the entry quotes the paper's own count of 36 for the experiments and does not resolve the two. The unit of analysis is a single layer's residual-stream direction per trait.

## How they did it
Vectors are built with the persona-vector recipe: Claude-3.7-Sonnet writes positive and negative instruction prompts per trait around neutral questions, the steered model generates answers to them, a judge scores each answer for trait expression, and the vector is the difference between mean hidden states over answers above 50 on that score and answers below it, averaged over all tokens and layers checked. The judge-filtered corpus is meant to strip content and keep style. Steering adds a multiple of the vector to the residual stream at inference; layer and multiplier are tuned per trait by a coarse integer sweep over a two-layer candidate set followed by a fine sweep at 0.1 increments, with the constraint that mean coherence must stay at or above 75 and an early stop once trait expression reaches 90. Three experiments follow: ranking all traits by their best-case expression on the extraction prompts; transferring each tuned vector to the PLUME email and summarization tasks and plotting extraction score against downstream score; and comparing four composition rules (orthogonalized, different layers, tuned mean, unit-norm mean) for two, then up to four, simultaneous vectors. Trait expression is judged on a 0-100 scale by one model family (the extraction judge) and on PLUME's per-preference Likert metric by GPT-4o; coherence is judged on 0-100 with a stricter 75 threshold than the 50 used elsewhere.

## What counts as an explanation here
A direction, plus the tuning recipe that makes it usable. There is no dictionary, no circuit and no causal decomposition of the model; the claim form is "this trait is linearly representable at this layer with this strength, and it generalises to these tasks". It is explicitly partial: the paper's contribution is the set of conditions under which the direction fails to do what its extraction score promises.

## How they judged success
Judge-scored trait expression on the extraction prompts, PLUME's per-preference component score on downstream tasks, a judge-scored coherence score, and the signed gap between extraction and downstream expression per trait. Composition is scored as mean trait expression per vector, the average over vectors, the signed change against the single-vector baseline, and coherence. Standard errors of the mean are printed in the composition table; no significance test against a control arm appears anywhere.

## What they found
Best-case extraction scores already split the traits in two: structure- and register-level traits (bullets, step-by-step, formal tone, rhetorical questions, all-caps emphasis, informal tone) are in the top ten for both models, while locally expressed devices (tweet style, third-person perspective, question-answering structure, rhyming, conditional expressions, screenplay) are in the bottom ten for both; some traits are strong in one model and weak in the other (emoji use for Qwen, onomatopoeia for Llama). Qwen's failures are mostly incoherence, Llama's mostly silence. Transfer is unreliable in both directions, with summarization degrading more traits than email, and two traits moving the same way in both models: second-person narrative and header-structured output transfer poorly, tweet style gains expression downstream. Under composition, every method loses at least 15 points of trait expression relative to the single-vector baseline; on Qwen the losses are 20.1 to 40.1 depending on method, on Llama 15.7 to 25.7. The only rule that keeps coherence high is the unit-norm mean, and it does so by flattening per-trait scaling, which can leave one trait dominating (Qwen, layer 20: 63.0 against 49.7; the same method at layer 16 drops trait expression by 40.1 while coherence reaches 97.0). Adding more vectors degrades expression under every method, and at four traits most methods produce no positive expression; for Qwen the unit-norm method at layer 20 balances best, for Llama the tuned mean.

## Limits and open problems they name
Tuning is not exhaustive: alpha, layer and per-trait coefficients interact, and the four-vector coefficient search is described as a hard optimisation they did not solve. Only open-weight models are used, so nothing is claimed about larger models. Evaluation is entirely LLM-as-a-judge, justified by resource limits and by the judges' prior human validation. The paper also names the interpretability consequence directly: if vectors do not transfer across tasks, using projection onto a steering vector as a readout of trait expression in a new setting is unreliable.

## What we take from it
Three things. (a) A measurement: the extraction-to-downstream expression gap per trait, computed from the same vector with no retuning, is the cheapest available test of whether a direction is a property of a concept or of the prompts it was fit on - and here the gap is large enough to matter for most traits. (b) A warning for every tuning-based account in this folder: the vector, its layer and its strength are chosen on the same prompts that score it, so best-case expression is an in-sample number, and a paper that reports only that number has not shown the direction is anything but prompt-shaped. (c) A composition result we should carry: several named directions added together do not simply add up, and orthogonalising them does not rescue this, so a feature dictionary cannot be assumed to support independent simultaneous edits - a concrete reason to measure interference rather than assume it away.

## Tags
unit: direction
form: steering
method: steering
eval: downstream-task | benchmark | human-rating
goal: control/editing | understanding
