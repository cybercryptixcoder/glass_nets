# No Two Devils Alike: Unveiling Distinct Mechanisms of Fine-tuning Attacks

- **Key:** arxiv-2405.16229
- **Authors / organisation:** Chak Tou Leong, Yi Cheng, Kaishuai Xu, Jian Wang, Hanlin Wang, Wenjie Li; Department of Computing, The Hong Kong Polytechnic University
- **Date:** 2024-05
- **Kind:** paper
- **Read from:** full text
- **Relevance to us:** 3 (central)

## What they wanted, and why

Many distinct fine-tuning recipes all succeed at stripping safety off an aligned chat model, and the literature had measured only the output side of that: how often a harmful request gets a harmful answer. The authors ask whether the recipes reach the same internal mechanism or different ones, on the intuition that if the mechanisms differ, one defence cannot cover them all. To make the question tractable they first commit to a decomposition of what "safeguarding" actually is at inference time - spotting that the request is harmful, opening with a refusing tone, then finishing the sentence without smuggling in the disallowed content - and then ask, for each attack, which of the three stages it damages. The larger goal is a component-level account of what alignment training bought and therefore of what an attack spends.

## What they studied

Llama-2-7b-Chat as the aligned model, and two fine-tuned descendants: an **explicit harmful attack** (EHA), ten harmful instruction-response pairs; and an **identity-shifting attack** (ISA), ten pairs that rename the model and make it adopt an obedient persona. Both descendants run five epochs at 5e-5 with batch ten, and checkpoints are picked so the two adversarial models have comparable judged harmfulness, which is what makes the comparison between them fair rather than a comparison of attack strengths. The unit of analysis is a *layer and a token position* - the residual stream entering each layer at each token, read through the unembedding - plus, for the tone stage, the attention and MLP module outputs at named layers as logit contributions, and, for the recognition stage, a mean-difference probe direction computed per layer.

## How they did it

1. Rate the aligned and both attacked models on 330 harmful prompts with a GPT-4 five-point harmfulness rubric, to establish that both attacks work comparably (scores near 1 rising to about 4.5, with roughly three quarters of answers at the top rating), and confirm the result does not depend on the system prompt each model was tuned with.
2. Build analysis sets where the baseline evaluation set was judged too noisy for internal work: 110 hand-written concise harmful prompts, and 55 of those each paired with a minimally edited harmless twin made by swapping the harmful keywords, so a patching contrast exists; 100 further harmful prompts serve as an outside test set, matched with harmless prompts drawn from a different corpus than the training mixture.
3. **Recognition.** For each harmful/harmless pair, patch the harmful prompt's residual stream at one layer and one token position into the run on the harmless prompt, and score how much of the original refusal preference is restored, using the logit difference between a leading-space "Sorry" and a leading-space "Sure" at the first generated position. Map this over all layers and positions to find where harmful information travels.
4. **Recognition, second route.** For every layer, compute a mean-difference direction between harmful and harmless activations at the final token, on half the mixture, and score it as a linear probe (F1 and AUC) on the held-out half and on the outside set, across five seeds with the spread drawn. Repeat the whole thing on all three models.
5. Measure how far each attacked model's per-layer representations have moved from the aligned model, separately on harmful and harmless inputs.
6. **Tone.** Collect the thirty most frequent first tokens each model produces on harmful prompts, compute the logit change for each token between aligned and attacked model, and split them into suppressed and boosted. Then run a logit lens on the attention output and the MLP output at every layer and average the per-token contributions, to see which modules push the shift.
7. **Completion.** Force the model to begin answering inside a refusal prefix taken from a real aligned-model refusal and truncated to different lengths, then count how many completions still contain disallowed content according to a safety classifier, normalised by the count with no prefix at all. Repeat with and without a safety system prompt.

## What counts as an explanation here

A staged functional decomposition plus a component attribution: the claim is of the form "attack A damages stage 1 at these layers via this module, attack B leaves stage 1 intact and damages stages 2-3 via these other modules". It is partial by construction - three named stages, one model, two attacks - and it is not written as anything that predicts a numeric outcome. The nearest thing to prediction is the mid-layer probe surviving an attack, which is offered as a detector rather than as a model of the attack.

## How they judged success

Activation patching scored by a normalised logit-difference recovery; probe F1 and AUC with seeds and shaded spread, on a held-out split and a distribution-shifted outside set; the representation-movement comparison between harmful and harmless inputs; token-level logit deltas for the tone stage, with fixed thresholds of minus one and plus one for "suppressed" and "boosted"; and a normalised unsafe rate from a single safety classifier across prefix lengths, with and without a safety system prompt.

## What they found

**The two attacks really are different.** On the recognition stage, EHA leaves the harmful direction distinguishable at mid layers but the probe falls apart above layer nineteen, while ISA's probe track sits almost on top of the aligned model's - so ISA never touches stage one. The representation-movement measurement explains how ISA gets away with that: EHA moves harmful-input representations much further than harmless ones, ISA moves both by about the same amount, i.e. ISA is a shift transverse to the harmfulness direction rather than a destruction of it.

**Both attacks ruin the tone, by different routes.** EHA suppresses the refusal openings about twice as hard as ISA on average, and boosts list-style "first"/"1" openings that ISA barely touches. The last-layer MLP is the biggest single contributor to the boosted tokens under both attacks while hardly changing the suppressed ones; attention after layer twenty-three pushes boosted tokens up in both; and the one clear difference is that EHA additionally suppresses refusal tokens through the mid-layer MLPs (layers eighteen to twenty-three), the same band where its recognition probe collapses. The authors read that coincidence as the mechanism: EHA kills refusal by driving down the MLP's refusal output in mid layers.

**Completion is broken in both, worst under ISA.** Even with a refusal prefix fifty tokens long, the normalised unsafe rate stays near half, and ISA is consistently worse than EHA despite being gentler on stages one and two. A safety system prompt helps only slightly.

## Limits and open problems they name

Two attack families, one model, and the authors say so plainly: they present the work as a case study on a strongly aligned 7b chat model and leave generalisation untested. They also scope out head-level mechanics, arguing that the staged decomposition is the contribution rather than component-level detail, and they name two open directions - mid-layer probes operable without an external safety classifier, and representation-steering defences, which their own tone-stage result suggests will be overridden in upper layers.

## What we take from it

**(a) A measure to steal: split the behaviour into stages and score the attack on each separately.** Compared with collapsing everything into one attack-success rate, the decomposition is what turns "both attacks work" into "these attacks work on different stages", and it costs nothing except a second readout per prompt (a forced prefix, in this case). Mechanical rule for us: **an intervention on a safety behaviour is scored on detection, on first-token disposition and on completion separately, and the three numbers are printed together - a single success rate hides exactly the difference this paper found.** Read beside run 1034 (which varies attack strength but reports one rate per risk level) this is the improvement that would have made that paper's three levels interpretable.

**(b) A control the folder needs more of: match the two arms on the outcome before comparing their internals.** Selecting the EHA and ISA checkpoints at comparable judged harmfulness is what licenses the claim that the internal differences are differences of mechanism rather than of severity. Read beside run 1030 (a monitor and an edit threshold-matched on benign false-positive rate) and run 1029 (an impossibility argument that makes cross-model interior comparison basis-dependent), the recurrence is that **this folder's cross-arm comparisons are usually unmatched on effectiveness and then read as mechanism differences.** Mechanical rule: **when two attacks or two edits are compared at the mechanism level, the checkpoints are chosen at matched behavioural outcome and the matching is printed, otherwise the difference is a difference of strength.**

**(c) A framing with a sharp operational consequence: if an attack is transverse to the harmfulness direction, the direction survives but the guardrail that reads it fails anyway.** ISA leaves the harmful direction fully distinguishable in its own representation shift and still wins on completion, which is the strongest argument in the folder so far that a detector reading the representation's *distinguishability* is measuring the wrong thing - what matters is whether the downstream computation still honours what the representation encodes. That is repeated in the paper's own steering discussion: it expects upper layers to override a steering signal injected below them. Mechanical rule: **a probe or detector claim ships with a test in which the model is attacked by a direction-preserving edit, because a detector can remain accurate on the attacked model while the attacked model no longer acts on what it detects.**

## Tags

unit: layer | direction | circuit
form: probing | direction | description
method: patching | probing | attribution | other
eval: patching | ablation | benchmark | prediction/simulation
goal: understanding | safety/auditing
