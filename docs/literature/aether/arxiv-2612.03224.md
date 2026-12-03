# Seen but Overruled: Why Multimodal LLM Judges Miss Visual Errors and What Repairs Them

- **Key:** arxiv-2612.03224
- **Authors / organisation:** Shuyang Hou, Xuan Qi, Ting Ye, Simon Shaolei Du; Paul G. Allen School of Computer Science & Engineering and Department of Biostatistics, University of Washington
- **Date:** 2026-12-02
- **Link:** https://arxiv.org/abs/2612.03224
- **Kind:** paper
- **Read from:** full text (v1 HTML build; S1-S6, appendices A-F; Tables 1, S6-S12, S15, S18, S19, S22, S24, S28, S29 read cell by cell; figures used through captions and the prose restating them)
- **Relevance to us:** 3 (central)

## What they wanted, and why

Multimodal models are now used as judges: they score other models' outputs, and they supply the reward
signal for training. A judge that rewards a fluent answer the image contradicts fails in both roles, and the
failure is common — earlier work found judges missing a third to a half of injected errors, and replacing
the image barely moving their score. The authors ask a question a verdict cannot answer on its own: when a
judge passes a false claim, is it **blind** (it never perceived the contradiction) or **overruled** (it holds
the contradiction internally and its score does not act on it)? The two failures have different remedies —
better perception versus better use of what was perceived — and telling them apart requires opening the
model rather than testing it from the outside. The larger goal is a causal account of how visual evidence
reaches a judge's score, and of whether repairing judges is possible at all. For us it is the closest thing
the folder holds to a **per-input, pre-intervention forecast of whether a specific case will be decided
wrong**: a linear read of one hidden state, taken before the model's own verdict exists.

## What they studied

Eleven open judges from five families (Qwen-VL, LLaVA, InternVL, Gemma, Idefics), 7B to 32B, including two
trained judges and two RL-debiased Perception-Judges; and four closed judges through APIs, one of which is
DeepSeek-V4.1-Flash (the family behind this reader). A judge receives an image, an instruction and a
response, and returns a score; its verdict is the expected score over the score tokens at the verdict
position. The unit of analysis is a **quadruple**: two paired images (each differing in one object,
attribute, count or relation) crossed with two responses that differ only in one claim, each response true of
exactly one image. Read-outs are L2-regularised logistic probes of the residual state at one layer and one
position; interventions are activation patching, attention knockout, and attention-head ablation and
transplant ranked by attribution patching.

## How they did it

The construction is the whole instrument. Because each image and each response appear once in a true and
once in a false pairing, no function of the image alone or the response alone can predict the label, and the
four scores of a quadruple decompose exactly into a mean, an image preference, a response preference and an
interaction term — the interaction being the visual evidence. The judge orders all four pairs correctly if
and only if the evidence exceeds both preferences in absolute value; quad accuracy is the share of
quadruples where it does, with sub-noise margins counted as failures. The same decomposition is then applied
to the probe logits, so a hidden state is scored by the identical rule. Probes are fitted on dev with the
construction labels only, the site and layer is selected by cross-fitted held-out AUROC on dev, refit, and
read once on test. The route from image to verdict is then traced by patching each token group's residual
state from the paired image, by knocking out attention edges, and by ablating or transplanting the
highest-attribution heads; failures are assigned an earliest failing stage (See, Compare, Rule). Finally
twelve remedies are compared on six judges under a single protocol: each is tuned on dev, admitted only if it
moves the scores of consistent inputs by at most a quarter point on average, frozen, and read once on test
against its own base judge.

## What counts as an explanation here

A **composite** account, in three layers. A benchmark that makes the quantity measurable at all (the exact
decomposition, which separates evidence from preference in any scalar read from a quadruple). A **circuit**:
one directed route from image tokens, through the claim tokens mid-depth, to the tokens after the response,
to the verdict position, with ten attention heads carrying it and late MLPs at the verdict position writing
it into the score together with a response preference. And a **probe**: a linear read of the hidden state
that answers, per input, whether the state carries the evidence the verdict failed to use. The authors
stress what the probe is worth — it is used to *repair* the judge and to *predict* which verdicts are wrong,
and it is validated against an encoder read of the raw inputs and against the judge's own zero-shot
self-check. It is partial by their own admission: the read-out alone orders only 56-74% of test quadruples.

## How they judged success

Quad accuracy against a chance floor of 1/6 and against human raters (five experts, 0.91, and a hand-scored
subset of 50); pair accuracy on the response side and the image side; the evidence and preference terms;
95% bootstrap intervals over image-grouped resamples; a declared 3-sigma tie width from
measured run-to-run score noise. Probe controls: an unrelated-image substitution, a token before the claim as
a negative control, a late-fusion selectivity control, regression of format variables, held-out-source
generalisation, and a label-flip null that permutes whole source groups. Causal controls: random heads of the
same count, patching from the wrong donor, and split-half module ablations. Remedy controls: a drift bound,
an external image-text encoder with the same labels, the judge's own zero-shot yes/no reading, and a
label-matched fine-tune. Fourteen predictions and criteria were fixed in writing before the test split was
read, and each is reported beside its outcome.

## What they found

Fifteen judges misjudge 37-84% of the quadruples — Flex-VL-7B 0.454, Qwen2.5-VL-7B 0.503, LLaVA-Critic-7B
0.416, InternVL3.5-8B 0.567, Qwen2.5-VL-32B 0.633; the closed judges, read from the integer they write,
0.474 to 0.603. The evidence is not absent: the evidence term is positive in the large majority of failures
(for judges read from an expected score, non-positive in only 10-23%), but the response preference matches or
exceeds it in 49-80% of failed quadruples. In every open judge the state holds a better verdict than the
scores: the probe reaches AUROC 0.83-0.90 at the claim at half to three-quarters of depth, orders 56-74% of
quadruples correctly where the same 25-65% figure applies to the verdicts, and beats the judge's own verdict
in all eleven, by 6 to 41 points. With the images of another quadruple the probe falls to chance, and the
token before the claim never leaves chance. On the pairs the verdict fails, the probe's interaction term
favours the true response in 84-94% of cases against a 95th-percentile label-flip null of at most 74%. The
route is the same in four families: visual tokens hold the image through early layers, claim tokens read it in
a narrow mid band, later template tokens take it over, the verdict position receives it last and takes it only
indirectly (its own attention to visual tokens is not where reliance comes from; cutting it moves reliance by
at most 0.002). Ten heads
carry it — ablating them removes 82-89% of the reliance, ablating ten random heads at most 6%. Late MLPs write
the score, and write the preference with it: the verdict-position MLPs of one model carry 0.88 of the
evidence and 0.89 of the preference, and with one traced exception no module carries one without the other.
On the repair side, under one pointwise protocol: grounding prompts change accuracy by -1.2 to +3.8 points,
attention and input edits by -0.6 to +4.0, more visual tokens by +0.2 to +2.4, chain-of-thought prompting
lowers it by 6 to 34 points wherever reasoning is generated, and RL debiasing leaves the two Perception-Judges
1.8 and 2.1 points below their parents. Re-reading the state works: fused with the score, a probe fitted on
construction labels improves all six base judges by 5.5 to 29.1 points, and stays above a read-out of an
external image-text encoder with the same labels (by 5.5-23.7 points) and above the judge's own zero-shot
consistency check (by 1.8-15.4) on every one. Written back inside the forward pass it gains 1.7 to 14.2 with a
mean-difference reader and 6.3-27.1 with a whitened one — the reader, not the edit, decides. Without
refitting it raises pair accuracy on human-preference pairs by 5.9-26.1 and on perceptual-perturbation pairs
by 3.8-35.3. And the same signal forecasts errors: an internal predictor reaches AUROC 0.80-0.88 on all seven
judges tested, above the judge's best output-level confidence on six by 1.4-15.5 points, supports abstention
that holds an accepted-and-wrong rate of 0.099 at a 0.10 bound in distribution, and — explicitly — does not
hold that bound under shift, exceeding it on five of seven targets and reaching 0.34.

## Limits and open problems they name

Analysis and repair need hidden states, so the four closed judges enter only the behavioural evaluation. The
benchmark is small for fine-tuning (5,713 quadruples, 2,875 long-form test items after invalid ones are
removed). The RL-debiasing audit holds only under the pointwise prompt. The abstention guarantee holds in
distribution only. The effect of the repair on agreement with human raters in ordinary scoring is not
measured. Their own record of failed predictions is substantial: stage labels cover only 36-53% of failed
pairs; three route predictions did not hold, including that more visual tokens would repair perception
failures more than ruling failures, and that moving the image after the response would help; the claim that
the preference and evidence directions compete at the verdict-writing MLPs failed on all three traced judges
because the two contrasts nearly share a direction; and of the four criteria for the in-forward-pass edit,
two failed everywhere and one on all but a single judge. Nine published baselines were reimplemented and only
three of the nine numbers their harness could check reproduced.

## What we take from it

A method, a measure, a control design and a warning.

**Method — the doubled-input contrast.** Crossing two examples that differ in exactly the factor under study,
then decomposing the scalar output exactly into main effects and an interaction, is the cheapest way to get a
quantity that no nuisance variable can fake. The same algebra applies to probe logits and to intervention
effects, which is what lets a decoded quantity and the model's own output be scored by the same rule.
**Measure — read-out against verdict, same rule.** A decoded quantity is only better than the model if it is
compared on the same items under the same decision rule; here that comparison is the paper's whole spine.
**Control — vary the reader, not the edit.** A write-back edit's gain is bounded by what the direction it
reads with can separate and the verdict cannot; changing only the reader moves one edit's gain from 1.7-14.2
to 6.3-27.1 points. Any steering experiment we run prints its reader's own accuracy on the cases the model
gets wrong.
**Warning — a guarantee spelled out that does not carry.** The in-distribution abstention risk is held to
0.099 against a 0.10 bound, and the same threshold admits errors at up to 0.34 on shifted data. Also: a
statistic computed on the model's own failures is selected on the model, and the paper shows how the
interaction contrast removes that bias.

## Tags

unit: feature | direction | head | circuit | layer
form: probe | circuit | causal-abstraction | steering
method: probing | patching | ablation | steering | circuit
eval: patching | prediction/simulation | faithfulness | human-rating
goal: understanding | safety/auditing | control/editing | evaluation-of-methods
